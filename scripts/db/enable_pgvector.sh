#!/usr/bin/env bash
set -euo pipefail

export AWS_PROFILE="${AWS_PROFILE:-chat-dev}"
AWS_REGION="ap-south-1"
STACK_NAME="DocPediaDataStack"
DB_NAME="docpedia"
MAX_TRIES=6
SLEEP_SECONDS=10

CLUSTER_ARN="$(
  aws cloudformation describe-stacks \
    --stack-name "${STACK_NAME}" \
    --region "${AWS_REGION}" \
    --profile "${AWS_PROFILE}" \
    --query "Stacks[0].Outputs[?OutputKey=='DocPediaDataClusterArn'].OutputValue | [0]" \
    --output text
)"

SECRET_ARN="$(
  aws cloudformation describe-stacks \
    --stack-name "${STACK_NAME}" \
    --region "${AWS_REGION}" \
    --profile "${AWS_PROFILE}" \
    --query "Stacks[0].Outputs[?OutputKey=='DocPediaDataSecretArn'].OutputValue | [0]" \
    --output text
)"

if [[ -z "${CLUSTER_ARN}" || "${CLUSTER_ARN}" == "None" || -z "${SECRET_ARN}" || "${SECRET_ARN}" == "None" ]]; then
  echo "Failed to resolve DocPediaDataClusterArn / DocPediaDataSecretArn from stack ${STACK_NAME}." >&2
  exit 1
fi

execute_with_resume_retry() {
  local sql="$1"
  local attempt=1
  local output=""

  while true; do
    if output="$(
      aws rds-data execute-statement \
        --resource-arn "${CLUSTER_ARN}" \
        --secret-arn "${SECRET_ARN}" \
        --database "${DB_NAME}" \
        --region "${AWS_REGION}" \
        --profile "${AWS_PROFILE}" \
        --sql "${sql}" \
        --query "records[0][0].stringValue" \
        --output text 2>&1
    )"; then
      printf '%s' "${output}"
      return 0
    fi

    if [[ "${output}" == *"DatabaseResumingException"* || "${output,,}" == *"resuming"* ]]; then
      if (( attempt >= MAX_TRIES )); then
        echo "Cluster still resuming after ${MAX_TRIES} retries." >&2
        return 1
      fi
      echo "Cluster resuming, retry ${attempt}/${MAX_TRIES}" >&2
      attempt=$((attempt + 1))
      sleep "${SLEEP_SECONDS}"
    else
      echo "RDS Data API execution failed (${output%%$'\n'*})." >&2
      return 1
    fi
  done
}

execute_with_resume_retry "CREATE EXTENSION IF NOT EXISTS vector;" >/dev/null
PGVECTOR_VERSION="$(execute_with_resume_retry "SELECT extversion FROM pg_extension WHERE extname = 'vector';")"

if [[ -z "${PGVECTOR_VERSION}" || "${PGVECTOR_VERSION}" == "None" ]]; then
  echo "pgvector extension version query returned empty result." >&2
  exit 1
fi

echo "pgvector version: ${PGVECTOR_VERSION}"
