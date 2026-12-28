import * as cdk from 'aws-cdk-lib/core';
import { Match, Template } from 'aws-cdk-lib/assertions';
import * as cxapi from 'aws-cdk-lib/cx-api';
import { SCRIBE_DEV } from '../bin/scribe';
import { ScribeStack } from '../lib/scribe-stack';

function synthesizeScribeTemplate(): Template {
  // Match infra/test/infra.test.ts: disable Docker asset bundling during Jest synthesis.
  const app = new cdk.App({
    context: {
      [cxapi.BUNDLING_STACKS]: [],
    },
  });

  const stack = new ScribeStack(app, 'ScribeDevTestStack', {
    env: SCRIBE_DEV,
  });

  return Template.fromStack(stack);
}

describe('DocPedia Scribe SC-0 Stack (scribe-dev)', () => {
  const template = synthesizeScribeTemplate();
  const rawTemplate = template.toJSON() as {
    Resources?: Record<string, { Type?: string; Properties?: Record<string, unknown> }>;
  };

  test('1. defines exactly 1 Python 3.12 Lambda, 1 HTTP API, 1 route GET /scribe/v0/health, and stack tags', () => {
    template.resourceCountIs('AWS::Lambda::Function', 1);
    template.hasResourceProperties('AWS::Lambda::Function', {
      Runtime: 'python3.12',
      Architectures: ['x86_64'],
      Handler: 'docpedia_scribe.lambda_handler.handler',
      MemorySize: 256,
      Timeout: 10,
      Tags: Match.arrayWith([{ Key: 'workstream', Value: 'scribe' }]),
    });
    template.hasResourceProperties('AWS::Lambda::Function', {
      Tags: Match.arrayWith([{ Key: 'unit', Value: 'SC-0' }]),
    });

    template.resourceCountIs('AWS::ApiGatewayV2::Api', 1);
    template.hasResourceProperties('AWS::ApiGatewayV2::Api', {
      ProtocolType: 'HTTP',
      CorsConfiguration: Match.absent(),
    });

    template.resourceCountIs('AWS::ApiGatewayV2::Stage', 1);
    template.hasResourceProperties('AWS::ApiGatewayV2::Stage', {
      StageName: '$default',
      AutoDeploy: true,
      DefaultRouteSettings: {
        ThrottlingRateLimit: 5,
        ThrottlingBurstLimit: 10,
      },
    });

    template.resourceCountIs('AWS::ApiGatewayV2::Route', 1);
    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'GET /scribe/v0/health',
      AuthorizationType: 'NONE',
    });
  });

  test('2. contains zero forbidden networking, database, storage, secrets, or Bedrock resources', () => {
    const forbiddenPrefixes = [
      'AWS::EC2::',
      'AWS::ElasticLoadBalancingV2::',
      'AWS::ECS::',
      'AWS::RDS::',
      'AWS::DynamoDB::',
      'AWS::SecretsManager::',
      'AWS::S3::',
      'AWS::Bedrock::',
    ];
    for (const [logicalId, resource] of Object.entries(rawTemplate.Resources ?? {})) {
      const rtype = resource.Type ?? '';
      for (const prefix of forbiddenPrefixes) {
        expect({ logicalId, rtype, forbidden: rtype.startsWith(prefix) }).toEqual({
          logicalId,
          rtype,
          forbidden: false,
        });
      }
    }
  });

  test('3. has zero IAM policy statements with wildcard Action ("*" or ":*") or Resource "*"', () => {
    // ScribeLambdaRole uses scribeLogGroup.grantWrite(...) with no AWSLambdaBasicExecutionRole
    // managed policy, so zero wildcard actions or resources appear in any role or policy.
    const roles = template.findResources('AWS::IAM::Role');
    for (const [logicalId, role] of Object.entries(roles)) {
      expect({
        logicalId,
        managedPolicyArns: role.Properties?.ManagedPolicyArns ?? [],
      }).toEqual({
        logicalId,
        managedPolicyArns: [],
      });
    }

    const policies = template.findResources('AWS::IAM::Policy');
    expect(Object.keys(policies).length).toBeGreaterThanOrEqual(1);
    for (const [logicalId, policy] of Object.entries(policies)) {
      const statements: Array<{ Action?: string | string[]; Resource?: unknown }> =
        policy.Properties?.PolicyDocument?.Statement ?? [];
      for (const stmt of statements) {
        const actions = Array.isArray(stmt.Action) ? stmt.Action : [stmt.Action];
        for (const action of actions) {
          const isWildcardAction =
            typeof action === 'string' && (action === '*' || action.endsWith(':*'));
          expect({ logicalId, action, isWildcardAction }).toEqual({
            logicalId,
            action,
            isWildcardAction: false,
          });
        }
        const resources = Array.isArray(stmt.Resource) ? stmt.Resource : [stmt.Resource];
        for (const res of resources) {
          expect({ logicalId, res }).not.toEqual({ logicalId, res: '*' });
        }
      }
    }
  });

  test('4. configures LogGroup retention to 30 days', () => {
    template.resourceCountIs('AWS::Logs::LogGroup', 1);
    template.hasResourceProperties('AWS::Logs::LogGroup', {
      RetentionInDays: 30,
    });
  });

  test('5. targets scribe-dev account 411169560189 in ap-south-1', () => {
    expect(SCRIBE_DEV.account).toBe('411169560189');
    expect(SCRIBE_DEV.region).toBe('ap-south-1');
  });
});
