"""Atualiza uma instância privada da API e confirma o modelo servido por HTTPS."""

import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

API_VERSION = "2025-09-01"
SECRETS = ("DATABASE_URL", "DAGSHUB_USER_TOKEN")
RUNTIME = (
    "DAGSHUB_REPO_OWNER",
    "DAGSHUB_REPO_NAME",
    "DAGSHUB_USERNAME",
    "MLFLOW_MODEL_NAME",
    "MLFLOW_MODEL_VERSION",
)


def required(name: str, pattern: str = r".+") -> str:
    value = os.getenv(name, "")
    if not re.fullmatch(pattern, value):
        raise ValueError(f"Configure {name} no ambiente azure-production.")
    return value


def runtime_variables() -> list[dict]:
    database_url = required("DATABASE_URL")
    try:
        database = urlsplit(database_url)
    except ValueError:
        raise ValueError("DATABASE_URL tem formato inválido.") from None
    if (
        database.scheme != "postgresql+psycopg"
        or not database.hostname
        or not database.username
        or not database.password
        or parse_qs(database.query).get("sslmode") != ["verify-full"]
    ):
        raise ValueError("DATABASE_URL exige credenciais PostgreSQL e sslmode=verify-full.")
    variables = [{"name": "TRACKING_BACKEND", "value": "dagshub"}]
    for name in RUNTIME:
        if name == "DAGSHUB_USERNAME" and not os.getenv(name):
            continue
        pattern = r"[1-9][0-9]*" if name == "MLFLOW_MODEL_VERSION" else r"[\w-][\w.-]*"
        variables.append({"name": name, "value": required(name, pattern)})
    variables.extend({"name": name, "secureValue": required(name)} for name in SECRETS)
    return variables


def build_request(current: dict, image: str, variables: list[dict]) -> dict:
    group = current["properties"]
    address = group.get("ipAddress") or {}
    subnets = group.get("subnetIds") or []
    containers = group["containers"]
    if (
        group.get("osType") != "Linux"
        or address.get("type") != "Private"
        or len(subnets) != 1
        or len(containers) != 1
        or [(p["port"], p.get("protocol", "TCP")) for p in address.get("ports", [])]
        != [(8000, "TCP")]
    ):
        raise ValueError("O destino deve ser um ACI Linux privado com uma API na porta 8000/TCP.")

    tolerated = {
        "containers",
        "ipAddress",
        "subnetIds",
        "osType",
        "restartPolicy",
        "sku",
        "provisioningState",
        "instanceView",
        "priority",
    }
    container = containers[0]
    old = container["properties"]
    known = {
        "image",
        "ports",
        "environmentVariables",
        "resources",
        "instanceView",
        "securityContext",
        "livenessProbe",
        "readinessProbe",
    }
    names = {"TRACKING_BACKEND", *SECRETS, *RUNTIME}
    if (
        (current.get("identity") or {}).get("type") not in (None, "None")
        or any(value for key, value in group.items() if key not in tolerated)
        or any(value for key, value in old.items() if key not in known)
        or any(item["name"] not in names for item in (old.get("environmentVariables") or []))
    ):
        raise ValueError("O ACI tem configurações adicionais que exigem revisão antes do deploy.")
    return {
        "location": current["location"],
        "tags": current.get("tags") or {},
        "properties": {
            "osType": "Linux",
            "restartPolicy": group.get("restartPolicy") or "Always",
            "sku": group.get("sku") or "Standard",
            **({"priority": group["priority"]} if group.get("priority") else {}),
            "ipAddress": {"type": "Private", "ports": [{"port": 8000, "protocol": "TCP"}]},
            "subnetIds": [{"id": subnets[0]["id"]}],
            "containers": [
                {
                    "name": container["name"],
                    "properties": {
                        "image": image,
                        "ports": [{"port": 8000, "protocol": "TCP"}],
                        "resources": old["resources"],
                        **{
                            key: old[key]
                            for key in ("livenessProbe", "readinessProbe")
                            if old.get(key)
                        },
                        "environmentVariables": variables,
                        "securityContext": {
                            "privileged": False,
                            "allowPrivilegeEscalation": False,
                            "runAsUser": 10001,
                            "runAsGroup": 10001,
                        },
                    },
                }
            ],
        },
    }


def azure(method: str, uri: str, body: Path | None = None) -> dict:
    args = ["az", "rest", "--method", method, "--uri", uri, "--only-show-errors"]
    if body is not None:
        args += ["--body", f"@{body}", "--output", "none"]
    else:
        args += ["--output", "json"]
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
        env={key: value for key, value in os.environ.items() if key not in SECRETS},
    )
    if result.returncode:
        # O corpo de erro da API pode incluir dados da requisição de implantação.
        raise RuntimeError(f"Azure ARM recusou {method.upper()}. Consulte os eventos do ACI.")
    return json.loads(result.stdout) if body is None else {}


def get_json(origin: str, route: str) -> dict:
    url = origin + route
    with urlopen(url, timeout=10) as response:
        if response.geturl() != url or response.status != 200:
            raise RuntimeError(f"Resposta inesperada de {route}.")
        return json.load(response)


def wait_for_deployment(uri: str, image: str, origin: str, model: str, model_hash: str) -> None:
    deadline = monotonic() + 600
    while monotonic() < deadline:
        group = azure("get", uri)["properties"]
        state = group.get("provisioningState")
        if state in {"Failed", "Canceled"}:
            raise RuntimeError("O ACI não concluiu a atualização. Consulte os eventos no Azure.")
        item = group["containers"][0]["properties"]
        running = item.get("instanceView", {}).get("currentState", {}).get("state")
        if state == "Succeeded" and running == "Running" and item["image"] == image:
            try:
                health = get_json(origin, "/health")
                ready = get_json(origin, "/ready")
                info = get_json(origin, "/v1/model")
                if (
                    health.get("status") == "ok"
                    and ready.get("status") == "ready"
                    and info.get("model_uri") == model
                    and info.get("model_sha256") == model_hash
                ):
                    return
            except (URLError, TimeoutError, ValueError, RuntimeError):
                pass
        sleep(10)
    raise RuntimeError("A API não confirmou a prontidão e o modelo aprovado no tempo esperado.")


def main() -> None:
    image = required("RELEASE_IMAGE", r"docker.io/mateusgab/previsao-tempo@sha256:[a-f0-9]{64}")
    subscription = required("AZURE_SUBSCRIPTION_ID", r"[a-fA-F0-9-]{36}")
    resource_group = required("AZURE_RESOURCE_GROUP", r"[\w.()-]{1,90}")
    name = required("AZURE_ACI_NAME", r"[a-z0-9][a-z0-9-]{0,62}")
    origin = required("AZURE_HEALTH_ORIGIN", r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?/?")
    model_hash = required("MLFLOW_MODEL_SHA256", r"[0-9a-f]{64}")
    variables = runtime_variables()
    model = f"models:/{os.environ['MLFLOW_MODEL_NAME']}/{os.environ['MLFLOW_MODEL_VERSION']}"
    uri = (
        f"https://management.azure.com/subscriptions/{subscription}/resourceGroups/"
        f"{resource_group}/providers/Microsoft.ContainerInstance/containerGroups/{name}"
        f"?api-version={API_VERSION}"
    )
    current = azure("get", uri)
    payload = build_request(current, image, variables)
    previous = current["properties"]["containers"][0]["properties"]["image"]
    print(f"Imagem anterior: {previous}", flush=True)
    with TemporaryDirectory(prefix="aci-release-") as folder:
        path = Path(folder) / "container-group.json"
        with path.open("x", encoding="utf-8") as file:
            json.dump(payload, file)
        azure("put", uri, path)
    wait_for_deployment(uri, image, origin.rstrip("/"), model, model_hash)
    print(f"ACI atualizado: {image} · {model}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, RuntimeError, subprocess.TimeoutExpired) as error:
        raise SystemExit(str(error)) from None
