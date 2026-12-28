#!/usr/bin/env bash
# Saves a Kalshi API key, encrypted, in your own AWS account, for the recorder's
# live stream.   Usage, in CloudShell: ./kalshi_key.sh ~/<the file Kalshi gave you>
set -euo pipefail
file="${1:?usage: ./kalshi_key.sh <private key file>}"
region=${AWS_REGION:-us-east-1}
grep -q "PRIVATE KEY" "$file" || { echo "$file doesn't look like a private key."; exit 1; }
read -rp "Key ID: " id
save() { aws ssm put-parameter --region "$region" --type SecureString --overwrite \
  --name "/cbb-winprob/$1" --value "$2" >/dev/null; }
save kalshi-key-id "$id"
save kalshi-private-key "file://$file"
echo "Saved. Now delete $file, and run ./cloudshell.sh to use the key."
