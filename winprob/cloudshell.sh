#!/usr/bin/env bash
# Deploys from AWS CloudShell, the terminal inside the AWS website, so nothing
# needs installing on your computer.   Usage: ./cloudshell.sh <your-ip>/32
set -euo pipefail
cd "$(dirname "$0")"
cidr="${1:?usage: ./cloudshell.sh <your-ip>/32   (find your IP at https://checkip.amazonaws.com in your browser)}"
version=1.9.8
if ! command -v terraform >/dev/null; then
  mkdir -p /tmp/bin
  [ -x /tmp/bin/terraform ] || {
    file="terraform_${version}_linux_amd64.zip"
    base="https://releases.hashicorp.com/terraform/$version"
    (cd /tmp && curl -sfLO "$base/$file" &&
      curl -sfL "$base/terraform_${version}_SHA256SUMS" | grep " $file\$" | sha256sum -c - &&
      unzip -qo "$file" terraform -d bin)
  }
  export PATH="/tmp/bin:$PATH"
fi
# CloudShell keeps only 1 GB between visits, and the AWS plugin is bigger than
# that. What Terraform must remember (infra/terraform.tfstate) stays in place.
export TF_DATA_DIR=/tmp/cbb-terraform
[ -f winprob/trader.py ] || echo "No winprob/trader.py here: it will record but not paper trade."
./deploy.sh "$cidr"
