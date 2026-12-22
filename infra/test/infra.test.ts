import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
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

describe('DocPedia Phase 1 chat-dev Stack', () => {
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

  test('serves web via CloudFront OAC with HTTPS redirect, default-only SPA rewrite, and /api/chat/* Function URL OAC', () => {
    template.resourceCountIs('AWS::CloudFront::OriginAccessControl', 2);
    template.hasResourceProperties('AWS::CloudFront::Distribution', {
      DistributionConfig: {
        DefaultRootObject: 'index.html',
        CustomErrorResponses: Match.absent(),
        DefaultCacheBehavior: {
          ViewerProtocolPolicy: 'redirect-to-https',
          ResponseHeadersPolicyId: {
            Ref: Match.stringLikeRegexp('^WebDefaultResponseHeadersPolicy'),
          },
          FunctionAssociations: [
            Match.objectLike({
              EventType: 'viewer-request',
              FunctionARN: {
                'Fn::GetAtt': [Match.stringLikeRegexp('^SpaRewriteFunction'), 'FunctionARN'],
              },
            }),
          ],
        },
        CacheBehaviors: Match.arrayWith([
          Match.objectLike({
            PathPattern: '/api/chat/*',
            AllowedMethods: ['GET', 'HEAD', 'OPTIONS', 'PUT', 'PATCH', 'POST', 'DELETE'],
            CachePolicyId: '4135ea2d-6df8-44a3-9df3-4b5a84be39ad',
            Compress: false,
            ResponseHeadersPolicyId: {
              Ref: Match.stringLikeRegexp('^ChatStreamResponseHeadersPolicy'),
            },
            ViewerProtocolPolicy: 'redirect-to-https',
            FunctionAssociations: Match.absent(),
          }),
        ]),
        Origins: Match.arrayWith([
          Match.objectLike({
            OriginAccessControlId: Match.anyValue(),
          }),
        ]),
      },
    });

    template.hasResourceProperties('AWS::CloudFront::Function', {
      AutoPublish: true,
      FunctionConfig: {
        Runtime: 'cloudfront-js-2.0',
      },
      FunctionCode: Match.stringLikeRegexp('lastSeg\\.indexOf\\("\\."\\) === -1'),
    });

    template.hasResourceProperties('AWS::CloudFront::OriginRequestPolicy', {
      OriginRequestPolicyConfig: {
        CookiesConfig: { CookieBehavior: 'none' },
        QueryStringsConfig: { QueryStringBehavior: 'none' },
        HeadersConfig: {
          HeaderBehavior: 'whitelist',
          Headers: [
            'Content-Type',
            'Accept',
            'X-DocPedia-Id-Token',
          ],
        },
      },
    });

    const originRequestPolicies = template.findResources('AWS::CloudFront::OriginRequestPolicy');
    for (const resource of Object.values(originRequestPolicies)) {
      const headers: string[] =
        (resource as { Properties?: { OriginRequestPolicyConfig?: { HeadersConfig?: { Headers?: string[] } } } })
          .Properties?.OriginRequestPolicyConfig?.HeadersConfig?.Headers ?? [];
      for (const header of headers) {
        expect(header.toLowerCase().startsWith('x-amz-')).toBe(false);
      }
    }

    const responseHeadersPolicies = template.findResources(
      'AWS::CloudFront::ResponseHeadersPolicy',
    );
    expect(Object.keys(responseHeadersPolicies)).toHaveLength(2);

    const expectedCsp =
      "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'self' https://*.execute-api.ap-south-1.amazonaws.com https://cognito-idp.ap-south-1.amazonaws.com; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'";

    template.hasResourceProperties('AWS::CloudFront::ResponseHeadersPolicy', {
      ResponseHeadersPolicyConfig: {
        SecurityHeadersConfig: {
          StrictTransportSecurity: {
            AccessControlMaxAgeSec: 63072000,
            IncludeSubdomains: true,
            Preload: false,
            Override: true,
          },
          ContentTypeOptions: { Override: true },
          FrameOptions: { FrameOption: 'DENY', Override: true },
          ReferrerPolicy: {
            ReferrerPolicy: 'strict-origin-when-cross-origin',
            Override: true,
          },
          ContentSecurityPolicy: {
            ContentSecurityPolicy: expectedCsp,
            Override: true,
          },
        },
        CustomHeadersConfig: Match.absent(),
      },
    });

    const webHeaderPolicy = Object.entries(responseHeadersPolicies).find(
      ([logicalId]) => logicalId.startsWith('WebDefaultResponseHeadersPolicy'),
    );
    expect(webHeaderPolicy).toBeDefined();
    expect(
      webHeaderPolicy![1].Properties?.ResponseHeadersPolicyConfig?.CustomHeadersConfig,
    ).toBeUndefined();
    expect(JSON.stringify(template.toJSON())).not.toContain(
      'Content-Security-Policy-Report-Only',
    );

    const streamHeaderPolicy = Object.entries(responseHeadersPolicies).find(
      ([logicalId]) => logicalId.startsWith('ChatStreamResponseHeadersPolicy'),
    );
    expect(streamHeaderPolicy).toBeDefined();
    expect(
      streamHeaderPolicy![1].Properties?.ResponseHeadersPolicyConfig,
    ).toEqual({
      Name: expect.any(String),
      Comment: expect.any(String),
      SecurityHeadersConfig: {
        StrictTransportSecurity: {
          AccessControlMaxAgeSec: 63072000,
          IncludeSubdomains: true,
          Preload: false,
          Override: true,
        },
        ContentTypeOptions: { Override: true },
      },
    });
  });

  test('configures Cognito User Pool with mandatory TOTP MFA, 15m tokens, and ClinicalReviewer group', () => {
    template.hasResourceProperties('AWS::Cognito::UserPool', {
      // CloudFormation represents cognito.Mfa.REQUIRED as MfaConfiguration: 'ON'
      MfaConfiguration: 'ON',
      EnabledMfas: ['SOFTWARE_TOKEN_MFA'],
      UsernameAttributes: ['email'],
      AdminCreateUserConfig: {
        AllowAdminCreateUserOnly: false,
      },
      Schema: Match.absent(),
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

    template.hasResourceProperties('AWS::Cognito::UserPoolGroup', {
      GroupName: 'ClinicalReviewer',
      Precedence: 1,
    });

    template.hasResourceProperties('AWS::Cognito::UserPoolGroup', {
      GroupName: 'VerifiedDoctor',
      Precedence: 2,
    });

    template.hasResourceProperties('AWS::Cognito::UserPoolGroup', {
      GroupName: 'PlatformAdmin',
      Precedence: 0,
    });

    const groupResources = template.findResources('AWS::Cognito::UserPoolGroup');
    const reviewerLogicalIds = Object.entries(groupResources)
      .filter(([, resource]) => resource.Properties?.GroupName === 'ClinicalReviewer')
      .map(([logicalId]) => logicalId);
    expect(reviewerLogicalIds).toHaveLength(1);
    expect(reviewerLogicalIds[0]).toMatch(/^ClinicalReviewerGroup/);

    template.hasResourceProperties('AWS::Cognito::UserPoolClient', {
      GenerateSecret: false,
      AccessTokenValidity: 15,
      IdTokenValidity: 15,
      RefreshTokenValidity: 10080, // 7 days in minutes
      EnableTokenRevocation: true,
      TokenValidityUnits: {
        AccessToken: 'minutes',
        IdToken: 'minutes',
        RefreshToken: 'minutes',
      },
      AllowedOAuthFlowsUserPoolClient: false,
      AllowedOAuthFlows: Match.absent(),
      CallbackURLs: Match.absent(),
      LogoutURLs: Match.absent(),
      ExplicitAuthFlows: Match.arrayWith([
        'ALLOW_USER_PASSWORD_AUTH',
        'ALLOW_USER_SRP_AUTH',
        'ALLOW_REFRESH_TOKEN_AUTH',
      ]),
    });
  });

  test('creates DynamoDB On-Demand tables with PAY_PER_REQUEST billing', () => {
    template.hasResource('AWS::DynamoDB::Table', {
      DeletionPolicy: 'Retain',
      UpdateReplacePolicy: 'Retain',
      Properties: {
        TableName: 'docpedia-chat-dev-doctor-profiles',
        BillingMode: 'PAY_PER_REQUEST',
        DeletionProtectionEnabled: true,
        KeySchema: [{ AttributeName: 'sub', KeyType: 'HASH' }],
        PointInTimeRecoverySpecification: {
          PointInTimeRecoveryEnabled: true,
        },
      },
    });

    template.hasResource('AWS::DynamoDB::Table', {
      DeletionPolicy: 'Retain',
      UpdateReplacePolicy: 'Retain',
      Properties: {
        TableName: 'docpedia-chat-dev-auth-audit',
        BillingMode: 'PAY_PER_REQUEST',
        DeletionProtectionEnabled: true,
        KeySchema: [
          { AttributeName: 'sub', KeyType: 'HASH' },
          { AttributeName: 'event_sk', KeyType: 'RANGE' },
        ],
        PointInTimeRecoverySpecification: {
          PointInTimeRecoveryEnabled: true,
        },
      },
    });

    template.hasResource('AWS::DynamoDB::Table', {
      DeletionPolicy: 'Delete',
      UpdateReplacePolicy: 'Delete',
      Properties: {
        TableName: 'docpedia-chat-dev-chat-history',
        BillingMode: 'PAY_PER_REQUEST',
        KeySchema: [
          { AttributeName: 'sub', KeyType: 'HASH' },
          { AttributeName: 'item_sk', KeyType: 'RANGE' },
        ],
        PointInTimeRecoverySpecification: {
          PointInTimeRecoveryEnabled: true,
        },
        TimeToLiveSpecification: {
          AttributeName: 'expires_at',
          Enabled: true,
        },
      },
    });
  });

  test('configures HTTP API JWT authorizer protecting /me, /me/verification, and /admin/{proxy+} while keeping /health public', () => {
    template.hasResourceProperties('AWS::ApiGatewayV2::Authorizer', {
      AuthorizerType: 'JWT',
      IdentitySource: ['$request.header.Authorization'],
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'GET /health',
      AuthorizationType: 'NONE',
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'GET /me',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'POST /me/verification',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'POST /admin/{proxy+}',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'GET /clinical/{proxy+}',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'GET /history',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'DELETE /history',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'GET /history/{proxy+}',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Route', {
      RouteKey: 'DELETE /history/{proxy+}',
      AuthorizationType: 'JWT',
      AuthorizerId: Match.anyValue(),
    });

    template.hasResourceProperties('AWS::ApiGatewayV2::Api', {
      CorsConfiguration: Match.objectLike({
        AllowMethods: Match.arrayWith(['GET', 'POST', 'DELETE', 'OPTIONS']),
      }),
    });
  });

  test('grants ApiHandlerRole least-privilege Bedrock InvokeModel permissions without wildcards', () => {
    template.hasResourceProperties('AWS::IAM::Policy', {
      PolicyDocument: {
        Statement: Match.arrayWith([
          Match.objectLike({
            Effect: 'Allow',
            Action: [
              'bedrock:InvokeModel',
              'bedrock:InvokeModelWithResponseStream',
            ],
            Resource: [
              'arn:aws:bedrock:ap-south-1:718205845785:inference-profile/in.anthropic.claude-haiku-4-5-20251001-v1:0',
              'arn:aws:bedrock:ap-south-1::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0',
              'arn:aws:bedrock:ap-south-2::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0',
              'arn:aws:bedrock:ap-south-1::foundation-model/amazon.titan-embed-text-v2:0',
            ],
          }),
        ]),
      },
    });
  });

  test('grants ApiHandlerRole least-privilege Cognito group sync permissions without wildcards', () => {
    template.hasResourceProperties('AWS::IAM::Policy', {
      PolicyDocument: {
        Statement: Match.arrayWith([
          Match.objectLike({
            Effect: 'Allow',
            Action: [
              'cognito-idp:AdminAddUserToGroup',
              'cognito-idp:AdminRemoveUserFromGroup',
              'cognito-idp:AdminUserGlobalSignOut',
            ],
            Resource: {
              'Fn::GetAtt': [Match.stringLikeRegexp('^DoctorUserPool'), 'Arn'],
            },
          }),
        ]),
      },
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
      if (
        logicalId.startsWith('ApiHandlerRole') ||
        logicalId.startsWith('ChatStreamRole')
      ) {
        expect({ logicalId, managedArns }).toEqual({
          logicalId,
          managedArns: [{ 'Fn::ImportValue': 'DocPediaDataApiPolicyArn' }],
        });
      } else {
        expect({ logicalId, managedArns }).toEqual({
          logicalId,
          managedArns: [],
        });
      }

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

  test('configures API Lambda with Aurora Data API retrieval env vars and imported policy', () => {
    template.hasResourceProperties('AWS::Lambda::Function', {
      Environment: {
        Variables: Match.objectLike({
          ENVIRONMENT: 'chat-dev',
          RETRIEVAL_BACKEND: 'aurora',
          DB_CLUSTER_ARN: { 'Fn::ImportValue': 'DocPediaDataClusterArn' },
          DB_SECRET_ARN: { 'Fn::ImportValue': 'DocPediaDataSecretArn' },
          DB_NAME: { 'Fn::ImportValue': 'DocPediaDataDbName' },
        }),
      },
    });
  });

  test('configures ChatStreamFunction, OAC Function URL, CloudFront permissions, and ChatStreamRole IAM', () => {
    template.hasResourceProperties('AWS::Logs::LogGroup', {
      RetentionInDays: 30,
    });

    template.hasResourceProperties('AWS::Lambda::Function', {
      Handler: 'run.sh',
      Runtime: 'python3.12',
      Architectures: ['x86_64'],
      MemorySize: 1024,
      Timeout: 120,
      ReservedConcurrentExecutions: Match.absent(),
      Layers: [
        'arn:aws:lambda:ap-south-1:753240598075:layer:LambdaAdapterLayerX86:30',
      ],
      Environment: {
        Variables: Match.objectLike({
          ENVIRONMENT: 'chat-dev',
          RETRIEVAL_BACKEND: 'aurora',
          ENABLE_DIAGNOSIS_CDS: 'false',
          AWS_LAMBDA_EXEC_WRAPPER: '/opt/bootstrap',
          AWS_LWA_INVOKE_MODE: 'RESPONSE_STREAM',
          AWS_LWA_READINESS_CHECK_PATH: '/api/chat/health',
          PORT: '8080',
        }),
      },
    });

    template.hasResourceProperties('AWS::Lambda::Url', {
      AuthType: 'AWS_IAM',
      InvokeMode: 'RESPONSE_STREAM',
    });

    template.hasResourceProperties('AWS::Lambda::Permission', {
      Action: 'lambda:InvokeFunctionUrl',
      Principal: 'cloudfront.amazonaws.com',
      SourceArn: {
        'Fn::Join': [
          '',
          [
            'arn:',
            { Ref: 'AWS::Partition' },
            ':cloudfront::',
            { Ref: 'AWS::AccountId' },
            ':distribution/',
            { Ref: Match.stringLikeRegexp('^WebDistribution') },
          ],
        ],
      },
    });

    template.hasResourceProperties('AWS::Lambda::Permission', {
      Action: 'lambda:InvokeFunction',
      Principal: 'cloudfront.amazonaws.com',
      InvokedViaFunctionUrl: true,
    });

    const policies = template.findResources('AWS::IAM::Policy');
    const chatStreamPolicyEntry = Object.entries(policies).find(([, res]) => {
      const roles = res.Properties?.Roles ?? [];
      return roles.some(
        (r: { Ref?: string }) =>
          typeof r?.Ref === 'string' && r.Ref.startsWith('ChatStreamRole'),
      );
    });
    expect(chatStreamPolicyEntry).toBeDefined();
    const statements = chatStreamPolicyEntry![1].Properties.PolicyDocument.Statement;
    expect(statements).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          Effect: 'Allow',
          Action: 'dynamodb:GetItem',
          Resource: {
            'Fn::GetAtt': [expect.stringMatching(/^DoctorProfilesTable/), 'Arn'],
          },
        }),
        expect.objectContaining({
          Effect: 'Allow',
          Action: 'dynamodb:PutItem',
          Resource: {
            'Fn::GetAtt': [expect.stringMatching(/^AuthAuditTable/), 'Arn'],
          },
        }),
        expect.objectContaining({
          Effect: 'Allow',
          Action: ['dynamodb:PutItem', 'dynamodb:UpdateItem'],
          Resource: {
            'Fn::GetAtt': [expect.stringMatching(/^ChatHistoryTable/), 'Arn'],
          },
        }),
        expect.objectContaining({
          Effect: 'Allow',
          Action: ['bedrock:InvokeModel', 'bedrock:InvokeModelWithResponseStream'],
          Resource: [
            'arn:aws:bedrock:ap-south-1:718205845785:inference-profile/in.anthropic.claude-haiku-4-5-20251001-v1:0',
            'arn:aws:bedrock:ap-south-1::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0',
            'arn:aws:bedrock:ap-south-2::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0',
            'arn:aws:bedrock:ap-south-1::foundation-model/amazon.titan-embed-text-v2:0',
          ],
        }),
      ]),
    );
    // Zero Cognito permissions on ChatStreamRole and exact ChatHistoryTable actions on both roles
    for (const stmt of statements) {
      const actions: string[] = Array.isArray(stmt.Action) ? stmt.Action : [stmt.Action];
      for (const action of actions) {
        expect(action).not.toMatch(/^cognito-idp:/);
      }
      const resStr = JSON.stringify(stmt.Resource);
      if (resStr.includes('ChatHistoryTable')) {
        expect(actions).toEqual(['dynamodb:PutItem', 'dynamodb:UpdateItem']);
        expect(stmt.Resource).toEqual({
          'Fn::GetAtt': [expect.stringMatching(/^ChatHistoryTable/), 'Arn'],
        });
      }
    }

    const apiPolicyEntry = Object.entries(policies).find(([, res]) => {
      const roles = res.Properties?.Roles ?? [];
      return roles.some(
        (r: { Ref?: string }) =>
          typeof r?.Ref === 'string' && r.Ref.startsWith('ApiHandlerRole'),
      );
    });
    expect(apiPolicyEntry).toBeDefined();
    const apiStatements = apiPolicyEntry![1].Properties.PolicyDocument.Statement;
    const apiChatHistoryStmt = apiStatements.find((s: { Resource?: unknown }) =>
      JSON.stringify(s.Resource).includes('ChatHistoryTable'),
    );
    expect(apiChatHistoryStmt).toBeDefined();
    expect(apiChatHistoryStmt.Action).toEqual([
      'dynamodb:PutItem',
      'dynamodb:UpdateItem',
      'dynamodb:Query',
      'dynamodb:GetItem',
      'dynamodb:BatchWriteItem',
    ]);
    expect(apiChatHistoryStmt.Resource).toEqual({
      'Fn::GetAtt': [expect.stringMatching(/^ChatHistoryTable/), 'Arn'],
    });

    template.hasResourceProperties('AWS::Lambda::Function', {
      Handler: 'app.lambda_handler.handler',
      Environment: {
        Variables: Match.objectLike({
          CHAT_HISTORY_TABLE: { Ref: Match.stringLikeRegexp('^ChatHistoryTable') },
        }),
      },
    });
    template.hasResourceProperties('AWS::Lambda::Function', {
      Handler: 'run.sh',
      Environment: {
        Variables: Match.objectLike({
          CHAT_HISTORY_TABLE: { Ref: Match.stringLikeRegexp('^ChatHistoryTable') },
        }),
      },
    });
  });

  test('exposes required stack outputs for CloudFront, HTTP API, and Cognito', () => {
    template.hasOutput('CloudFrontUrl', {});
    template.hasOutput('HttpApiUrl', {});
    template.hasOutput('CognitoUserPoolId', {});
    template.hasOutput('CognitoClientId', {});
  });

  test('enforces immutable AuthAudit DENY statements on both Lambda roles and 30-day retention on all LogGroups', () => {
    const logGroups = template.findResources('AWS::Logs::LogGroup');
    expect(Object.keys(logGroups).length).toBeGreaterThanOrEqual(3);
    for (const [logicalId, resource] of Object.entries(logGroups)) {
      expect({
        logicalId,
        retention: resource.Properties?.RetentionInDays,
      }).toEqual({
        logicalId,
        retention: 30,
      });
    }

    const policies = template.findResources('AWS::IAM::Policy');
    for (const rolePrefix of ['ApiHandlerRole', 'ChatStreamRole']) {
      const policyEntry = Object.entries(policies).find(([, res]) => {
        const roles = res.Properties?.Roles ?? [];
        return roles.some(
          (r: { Ref?: string }) =>
            typeof r?.Ref === 'string' && r.Ref.startsWith(rolePrefix),
        );
      });
      expect(policyEntry).toBeDefined();
      const statements = policyEntry![1].Properties.PolicyDocument.Statement;
      expect(statements).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            Effect: 'Deny',
            Action: [
              'dynamodb:UpdateItem',
              'dynamodb:DeleteItem',
              'dynamodb:BatchWriteItem',
            ],
            Resource: {
              'Fn::GetAtt': [expect.stringMatching(/^AuthAuditTable/), 'Arn'],
            },
          }),
        ]),
      );
    }
  });

  test('writes patientContextEnabled: false into runtime config.json in DeployWebAssets', () => {
    const outdir = fs.mkdtempSync(path.join(os.tmpdir(), 'docpedia-cdk-cfg-'));
    try {
      const app = new cdk.App({
        outdir,
        context: { [cxapi.BUNDLING_STACKS]: [] },
      });
      new InfraStack(app, 'DocPediaCfgCheckStack', {
        env: { account: '718205845785', region: 'ap-south-1' },
      });
      const assembly = app.synth();
      const assetDirs = fs
        .readdirSync(assembly.directory)
        .filter((name) => name.startsWith('asset.'));
      const cfgFiles = assetDirs
        .map((dir) => path.join(assembly.directory, dir, 'config.json'))
        .filter((filePath) => fs.existsSync(filePath));
      expect(cfgFiles.length).toBeGreaterThanOrEqual(1);
      const parsed = JSON.parse(fs.readFileSync(cfgFiles[0], 'utf-8')) as {
        patientContextEnabled?: unknown;
      };
      expect(parsed.patientContextEnabled).toBe(false);
    } finally {
      fs.rmSync(outdir, { recursive: true, force: true });
    }
  });

  test('bundles orchestrator/claim_data/*.json in both ApiHandlerFunction and ChatStreamFunction', () => {
    const lambdaModule = require('aws-cdk-lib/aws-lambda') as typeof import('aws-cdk-lib/aws-lambda');
    const captured: Array<{ command?: string[] }> = [];
    const origFromAsset = lambdaModule.Code.fromAsset.bind(lambdaModule.Code);
    const spy = jest
      .spyOn(lambdaModule.Code, 'fromAsset')
      .mockImplementation((assetPath, options) => {
        captured.push({ command: options?.bundling?.command });
        return origFromAsset(assetPath, options);
      });
    try {
      const app = new cdk.App({
        context: { [cxapi.BUNDLING_STACKS]: [] },
      });
      new InfraStack(app, 'DocPediaClaimDataBundleCheck', {
        env: { account: '718205845785', region: 'ap-south-1' },
      });
    } finally {
      spy.mockRestore();
    }

    const joinedCommands = captured
      .map((item) => (item.command ?? []).join(' '))
      .filter((cmd) => cmd.includes('orchestrator'));
    expect(joinedCommands.length).toBe(2);
    for (const cmd of joinedCommands) {
      expect(cmd).toContain('mkdir -p /asset-output/app /asset-output/tools /asset-output/orchestrator /asset-output/orchestrator/retrieval /asset-output/orchestrator/claim_data');
      expect(cmd).toContain('cp orchestrator/claim_data/*.py /asset-output/orchestrator/claim_data/');
      expect(cmd).toContain('cp orchestrator/claim_data/*.json /asset-output/orchestrator/claim_data/');
    }
  });
});
