import * as cdk from 'aws-cdk-lib/core';
import { Match, Template } from 'aws-cdk-lib/assertions';
import * as cxapi from 'aws-cdk-lib/cx-api';
import { InfraStack } from '../lib/infra-stack';

function synthesizeTestTemplate(): Template {
  const app = new cdk.App({
    context: {
      [cxapi.BUNDLING_STACKS]: [],
    },
  });

  const stack = new InfraStack(app, 'DocPediaDevTestStack', {
    env: {
      account: '718205845785',
      region: 'ap-south-1',
    },
  });

  return Template.fromStack(stack);
}

describe('DocPedia Phase 0 chat-dev Stack', () => {
  const template = synthesizeTestTemplate();

  test('enforces S3 BlockPublicAccess, AES-256 encryption, and SSL-only policy', () => {
    template.hasResourceProperties('AWS::S3::Bucket', {
      PublicAccessBlockConfiguration: {
        BlockPublicAcls: true,
        BlockPublicPolicy: true,
        IgnorePublicAcls: true,
        RestrictPublicBuckets: true,
      },
      BucketEncryption: {
        ServerSideEncryptionConfiguration: [
          {
            ServerSideEncryptionByDefault: {
              SSEAlgorithm: 'AES256',
            },
          },
        ],
      },
    });

    template.hasResourceProperties('AWS::S3::BucketPolicy', {
      PolicyDocument: {
        Statement: Match.arrayWith([
          Match.objectLike({
            Effect: 'Deny',
            Condition: {
              Bool: {
                'aws:SecureTransport': 'false',
              },
            },
          }),
        ]),
      },
    });
  });

  test('serves web via CloudFront OAC with HTTPS redirect', () => {
    template.resourceCountIs('AWS::CloudFront::OriginAccessControl', 1);
    template.hasResourceProperties('AWS::CloudFront::Distribution', {
      DistributionConfig: {
        DefaultRootObject: 'index.html',
        DefaultCacheBehavior: {
          ViewerProtocolPolicy: 'redirect-to-https',
        },
        Origins: Match.arrayWith([
          Match.objectLike({
            OriginAccessControlId: Match.anyValue(),
          }),
        ]),
      },
    });
  });

  test('configures Cognito User Pool with mandatory TOTP MFA and SPA PKCE client', () => {
    template.hasResourceProperties('AWS::Cognito::UserPool', {
      // CloudFormation represents cognito.Mfa.REQUIRED as MfaConfiguration: 'ON'
      MfaConfiguration: 'ON',
      EnabledMfas: ['SOFTWARE_TOKEN_MFA'],
      UsernameAttributes: ['email'],
      Policies: {
        PasswordPolicy: {
          MinimumLength: 12,
          RequireLowercase: true,
          RequireUppercase: true,
          RequireNumbers: true,
          RequireSymbols: true,
        },
      },
    });

    template.hasResourceProperties('AWS::Cognito::UserPoolClient', {
      GenerateSecret: false,
      AllowedOAuthFlows: ['code'],
      AllowedOAuthFlowsUserPoolClient: true,
      ExplicitAuthFlows: Match.arrayWith(['ALLOW_USER_SRP_AUTH']),
    });
  });

  test('configures Python 3.12 FastAPI Lambda and HTTP API GET /health with restricted CORS', () => {
    template.hasResourceProperties('AWS::Lambda::Function', {
      Runtime: 'python3.12',
      Handler: 'app.lambda_handler.handler',
      Environment: {
        Variables: {
          ENVIRONMENT: 'chat-dev',
          BEDROCK_FAST_MODEL_ID: 'in.anthropic.claude-haiku-4-5-20251001-v1:0',
          BEDROCK_ANSWER_MODEL_ID: 'in.anthropic.claude-haiku-4-5-20251001-v1:0',
          BEDROCK_EMBEDDING_MODEL_ID: 'amazon.titan-embed-text-v2:0',
        },
      },
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Api', {
      ProtocolType: 'HTTP',
      CorsConfiguration: {
        AllowOrigins: Match.arrayWith(['http://localhost:3000']),
      },
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'GET /health',
    });
  });

  test('deploys zero hourly-billed idle resources or NAT Gateways (Rule 10)', () => {
    template.resourceCountIs('AWS::EC2::NatGateway', 0);
    template.resourceCountIs('AWS::EC2::VPC', 0);
    template.resourceCountIs('AWS::RDS::DBCluster', 0);
    template.resourceCountIs('AWS::RDS::DBInstance', 0);
    template.resourceCountIs('AWS::OpenSearchService::Domain', 0);
    template.resourceCountIs('AWS::Neptune::DBCluster', 0);
    template.resourceCountIs('AWS::ElastiCache::CacheCluster', 0);
    template.resourceCountIs('AWS::ECS::Service', 0);
    template.resourceCountIs('AWS::ElasticLoadBalancingV2::LoadBalancer', 0);
    template.resourceCountIs('AWS::WAFv2::WebACL', 0);
  });

  test('contains zero wildcard * IAM actions, resources, or managed policies (Rule 4)', () => {
    const policies = template.findResources('AWS::IAM::Policy');
    for (const [logicalId, resource] of Object.entries(policies)) {
      const statements = resource.Properties?.PolicyDocument?.Statement ?? [];
      for (const stmt of statements) {
        const actions: string[] = Array.isArray(stmt.Action)
          ? stmt.Action
          : [stmt.Action];
        const resources: unknown[] = Array.isArray(stmt.Resource)
          ? stmt.Resource
          : [stmt.Resource];

        for (const action of actions) {
          expect({ logicalId, action }).not.toEqual(
            expect.objectContaining({ action: expect.stringContaining('*') }),
          );
        }
        for (const res of resources) {
          expect({ logicalId, res }).not.toEqual(
            expect.objectContaining({ res: '*' }),
          );
        }
      }
    }

    const roles = template.findResources('AWS::IAM::Role');
    for (const [logicalId, resource] of Object.entries(roles)) {
      const managedArns = resource.Properties?.ManagedPolicyArns ?? [];
      expect({ logicalId, managedArns }).toEqual({
        logicalId,
        managedArns: [],
      });

      const inlinePolicies = resource.Properties?.Policies ?? [];
      for (const policy of inlinePolicies) {
        for (const stmt of policy.PolicyDocument?.Statement ?? []) {
          const actions: string[] = Array.isArray(stmt.Action)
            ? stmt.Action
            : [stmt.Action];
          const resources: unknown[] = Array.isArray(stmt.Resource)
            ? stmt.Resource
            : [stmt.Resource];

          for (const action of actions) {
            expect({ logicalId, action }).not.toEqual(
              expect.objectContaining({ action: expect.stringContaining('*') }),
            );
          }
          for (const res of resources) {
            expect({ logicalId, res }).not.toEqual(
              expect.objectContaining({ res: '*' }),
            );
          }
        }
      }
    }
  });

  test('exposes required stack outputs for CloudFront, HTTP API, and Cognito', () => {
    template.hasOutput('CloudFrontUrl', {});
    template.hasOutput('HttpApiUrl', {});
    template.hasOutput('CognitoUserPoolId', {});
    template.hasOutput('CognitoClientId', {});
  });
});
