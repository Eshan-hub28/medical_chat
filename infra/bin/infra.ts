#!/usr/bin/env node
import * as cdk from 'aws-cdk-lib/core';
import { DocPediaDataStack } from '../lib/data-stack';
import { InfraStack } from '../lib/infra-stack';

const app = new cdk.App();

new InfraStack(app, 'DocPediaDevStack', {
  env: {
    account: '718205845785',
    region: 'ap-south-1',
  },
  description: 'DocPedia Phase 0 baseline stack for chat-dev (~$0 idle cost)',
  tags: {
    Project: 'DocPedia',
    Environment: 'chat-dev',
    Phase: 'phase0',
    CostCenter: 'docpedia-org-monthly',
  },
});

const owner = String(app.node.tryGetContext('owner') ?? 'eshan');

new DocPediaDataStack(app, 'DocPediaDataStack', {
  env: {
    account: '718205845785',
    region: 'ap-south-1',
  },
  description:
    'DocPedia Aurora PostgreSQL Serverless v2 + RDS Data API (0-2 ACU auto-pause)',
  tags: {
    project: 'docpedia',
    env: 'dev',
    owner,
  },
});
