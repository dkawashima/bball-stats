# One small Fargate task in the default VPC. No load balancer: the task gets a
# public IP, reachable only from allowed_cidr.
terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

variable "region" { default = "us-east-1" }
variable "name" { default = "cbb-winprob" }
variable "allowed_cidr" {
  description = "Who may reach the API, e.g. your IP as 203.0.113.7/32"
  type        = string
}
variable "running" {
  description = "Number of tasks: 0 or 1. 0 stops compute charges."
  default     = 1
}

variable "recording" {
  description = "1 also runs the live recorder and paper trader; 0 stops it."
  default     = 1
}

variable "kalshi" {
  description = "1 once a read-only Kalshi key is saved in Parameter Store, for its live stream."
  default     = 0
}

locals {
  kalshi_keys = var.kalshi == 1 ? {
    KALSHI_KEY_ID      = "/${var.name}/kalshi-key-id"
    KALSHI_PRIVATE_KEY = "/${var.name}/kalshi-private-key"
  } : {}
}

data "aws_caller_identity" "me" {}

provider "aws" { region = var.region }

data "aws_vpc" "default" { default = true }
data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

resource "aws_ecr_repository" "app" {
  name         = var.name
  force_delete = true
}

resource "aws_cloudwatch_log_group" "app" {
  name              = "/ecs/${var.name}"
  retention_in_days = 14
}

resource "aws_iam_role" "execution" {
  name = "${var.name}-execution"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "execution" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role_policy" "kalshi" {
  count = var.kalshi
  role  = aws_iam_role.execution.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = "ssm:GetParameters"
      Resource = [for path in local.kalshi_keys :
      "arn:aws:ssm:${var.region}:${data.aws_caller_identity.me.account_id}:parameter${path}"]
    }]
  })
}

resource "aws_security_group" "app" {
  name   = var.name
  vpc_id = data.aws_vpc.default.id

  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = [var.allowed_cidr]
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_ecs_cluster" "app" { name = var.name }

resource "aws_ecs_task_definition" "app" {
  family                   = var.name
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.execution.arn
  container_definitions = jsonencode([{
    name         = var.name
    image        = "${aws_ecr_repository.app.repository_url}:latest"
    portMappings = [{ containerPort = 8000 }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.app.name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "app"
      }
    }
  }])
}

resource "aws_ecs_service" "app" {
  name            = var.name
  cluster         = aws_ecs_cluster.app.id
  task_definition = aws_ecs_task_definition.app.arn
  desired_count   = var.running
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.app.id]
    assign_public_ip = true
  }
}

# The recorder: plays and prices to S3. It only makes outbound connections
# (ESPN's push feed uses port 9573), so nothing can connect to it.
resource "aws_s3_bucket" "recordings" { bucket_prefix = "${var.name}-recordings-" }

resource "aws_s3_bucket_public_access_block" "recordings" {
  bucket                  = aws_s3_bucket.recordings.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_iam_role" "recorder" {
  name               = "${var.name}-recorder"
  assume_role_policy = aws_iam_role.execution.assume_role_policy
}

resource "aws_iam_role_policy" "recorder" {
  role = aws_iam_role.recorder.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "s3:PutObject"
      Resource = "${aws_s3_bucket.recordings.arn}/*"
    }]
  })
}

resource "aws_security_group" "recorder" {
  name   = "${var.name}-recorder"
  vpc_id = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_ecs_task_definition" "recorder" {
  family                   = "${var.name}-recorder"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 1024
  memory                   = 2048
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.recorder.arn
  container_definitions = jsonencode([{
    name        = "recorder"
    image       = "${aws_ecr_repository.app.repository_url}:latest"
    command     = ["python", "-m", "winprob.recorder", "--out", "/tmp/live"]
    stopTimeout = 60
    environment = [
      { name = "RECORDINGS_BUCKET", value = aws_s3_bucket.recordings.bucket },
      { name = "AWS_REGION", value = var.region },
    ]
    secrets = [for name, path in local.kalshi_keys : { name = name, valueFrom = path }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.app.name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "recorder"
      }
    }
  }])
}

resource "aws_ecs_service" "recorder" {
  name            = "${var.name}-recorder"
  cluster         = aws_ecs_cluster.app.id
  task_definition = aws_ecs_task_definition.recorder.arn
  desired_count   = var.recording
  launch_type     = "FARGATE"
  # Never two at once: they would record everything twice.
  deployment_minimum_healthy_percent = 0
  deployment_maximum_percent         = 100

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.recorder.id]
    assign_public_ip = true
  }
}

output "recordings" { value = aws_s3_bucket.recordings.bucket }
output "ecr_url" { value = aws_ecr_repository.app.repository_url }
output "region" { value = var.region }
output "name" { value = var.name }
