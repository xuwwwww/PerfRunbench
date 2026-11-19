"""Read-only AWS candidate inventory. This script never provisions resources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


def aws(args: list[str]) -> dict:
    result = subprocess.run(["aws", *args, "--output", "json", "--no-cli-pager"], capture_output=True, text=True, timeout=60)
    if result.returncode:
        return {"unavailable": result.stderr.strip(), "return_code": result.returncode}
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    region = "us-east-1"
    types = ("c5.metal", "m5.metal")
    inventory = {"schema_version": "1.0", "resources_provisioned": False,
        "instances": aws(["ec2", "describe-instance-types", "--region", region, "--instance-types", *types]),
        "quota": aws(["service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code", "L-1216C47A", "--region", region]),
        "prices": {}}
    for name in types:
        request = {"ServiceCode": "AmazonEC2", "Filters": [
            {"Type": "TERM_MATCH", "Field": key, "Value": value} for key, value in {
                "instanceType": name, "location": "US East (N. Virginia)", "operatingSystem": "Linux",
                "tenancy": "Shared", "preInstalledSw": "NA", "capacitystatus": "Used"}.items()]}
        path = args.output / f"price-query-{name}.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        raw = aws(["pricing", "get-products", "--region", region, "--cli-input-json", "file://" + str(path.resolve())])
        inventory["prices"][name] = raw
    (args.output / "aws-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    summary = {"quota_vcpus": inventory["quota"].get("Quota", {}).get("Value"), "candidates": []}
    for item in inventory["instances"].get("InstanceTypes", []):
        name = item["InstanceType"]
        prices = []
        for encoded in inventory["prices"].get(name, {}).get("PriceList", []):
            product = json.loads(encoded)
            for term in product.get("terms", {}).get("OnDemand", {}).values():
                prices += [{"unit": dim["unit"], "usd": dim["pricePerUnit"]["USD"]} for dim in term["priceDimensions"].values()]
        summary["candidates"].append({"instance_type": name, "vcpus": item["VCpuInfo"]["DefaultVCpus"],
                                      "bare_metal": item["BareMetal"], "prices": prices})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
