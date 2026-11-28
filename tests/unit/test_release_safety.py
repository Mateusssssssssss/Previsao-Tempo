from copy import deepcopy

import pytest

from scripts.azure_aci_release import build_request


@pytest.fixture
def aci():
    return {
        "location": "brazilsouth",
        "tags": {"service": "weather"},
        "properties": {
            "osType": "Linux",
            "ipAddress": {
                "type": "Private",
                "ip": "10.0.2.4",
                "ports": [{"port": 8000, "protocol": "TCP"}],
            },
            "subnetIds": [{"id": "subnet-id"}],
            "restartPolicy": "OnFailure",
            "containers": [
                {
                    "name": "weather",
                    "properties": {
                        "image": "old-image",
                        "resources": {"requests": {"cpu": 1, "memoryInGB": 1.5}},
                        "environmentVariables": [{"name": "DATABASE_URL"}],
                    },
                }
            ],
        },
    }


def test_redeploy_keeps_private_network_and_secure_variables(aci):
    original = deepcopy(aci)
    variables = [{"name": "DATABASE_URL", "secureValue": "fixture"}]
    request = build_request(aci, "new-image", variables)
    assert aci == original
    properties = request["properties"]
    assert properties["subnetIds"] == original["properties"]["subnetIds"]
    assert properties["ipAddress"] == {
        "type": "Private",
        "ports": [{"port": 8000, "protocol": "TCP"}],
    }
    assert properties["restartPolicy"] == "OnFailure"
    container = properties["containers"][0]["properties"]
    assert container["image"] == "new-image"
    assert container["environmentVariables"] == variables
    assert container["securityContext"]["allowPrivilegeEscalation"] is False


def test_redeploy_refuses_public_access_and_unmanaged_settings(aci):
    aci["properties"]["ipAddress"]["type"] = "Public"
    with pytest.raises(ValueError, match="ACI Linux privado"):
        build_request(aci, "new-image", [])
    aci["properties"]["ipAddress"]["type"] = "Private"
    aci["properties"]["containers"][0]["properties"]["environmentVariables"].append(
        {"name": "UNMANAGED_SECRET"}
    )
    with pytest.raises(ValueError, match="configurações adicionais"):
        build_request(aci, "new-image", [])
