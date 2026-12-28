#!/usr/bin/env bash
# Usage: ./deploy.sh <your-ip>/32     Needs AWS credentials, docker, terraform.
set -euo pipefail
cd "$(dirname "$0")"
cidr="${1:?usage: ./deploy.sh <your-ip>/32}"
tf() { terraform -chdir=infra "$@"; }
region=${AWS_REGION:-us-east-1}
export TF_VAR_region="$region" TF_VAR_allowed_cidr="$cidr"

# Use Kalshi's live stream if kalshi_key.sh has saved a key.
if aws ssm get-parameter --region "$region" --name /cbb-winprob/kalshi-private-key >/dev/null 2>&1; then
  export TF_VAR_kalshi=1
else
  echo "No Kalshi key saved: prices will be checked every second instead of streamed."
fi

tf init -input=false
# Create the registry first so the image exists before the service starts.
tf apply -target=aws_ecr_repository.app -target=output.ecr_url
url=$(tf output -raw ecr_url)
aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "${url%%/*}"
docker build --platform linux/amd64 -t "$url:latest" .
docker push "$url:latest"
tf apply
name=$(tf output -raw name)
aws ecs update-service --region "$region" --cluster "$name" --service "$name" --force-new-deployment >/dev/null
aws ecs update-service --region "$region" --cluster "$name" --service "$name-recorder" --force-new-deployment >/dev/null

echo "Waiting for the task to start..."
aws ecs wait services-stable --region "$region" --cluster "$name" --services "$name"
task=$(aws ecs list-tasks --region "$region" --cluster "$name" --query 'taskArns[0]' --output text)
eni=$(aws ecs describe-tasks --region "$region" --cluster "$name" --tasks "$task" \
  --query "tasks[0].attachments[0].details[?name=='networkInterfaceId'].value" --output text)
ip=$(aws ec2 describe-network-interfaces --region "$region" --network-interface-ids "$eni" \
  --query 'NetworkInterfaces[0].Association.PublicIp' --output text)
echo "http://$ip:8000/games"
echo "recordings: s3://$(tf output -raw recordings)"
echo "is ESPN's push feed connected? aws logs tail /ecs/$name --region $region --since 10m | grep -i push"
