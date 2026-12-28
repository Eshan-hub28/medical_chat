#!/usr/bin/env node
import * as cdk from 'aws-cdk-lib/core';
import { ScribeStack } from '../lib/scribe-stack';

export const SCRIBE_DEV = {
  account: '411169560189',
  region: 'ap-south-1',
};

if (require.main === module) {
  const app = new cdk.App();

  new ScribeStack(app, 'ScribeDevStack', {
    env: SCRIBE_DEV,
    description: 'DocPedia Scribe SC-0 minimal skeleton stack for scribe-dev (ap-south-1)',
  });
}
