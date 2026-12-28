import * as path from 'path';
import * as cdk from 'aws-cdk-lib/core';
import { Construct } from 'constructs';
import * as apigwv2 from 'aws-cdk-lib/aws-apigatewayv2';
import { HttpLambdaIntegration } from 'aws-cdk-lib/aws-apigatewayv2-integrations';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as logs from 'aws-cdk-lib/aws-logs';

const SAM_BUILD_IMAGE =
  'public.ecr.aws/sam/build-python3.12@sha256:c0f06b647c1945ab5e3709ecc0b503385a0d87155ae6172dc5985e9db9ebbb07';

export class ScribeStack extends cdk.Stack {
  public readonly httpApiUrl: cdk.CfnOutput;

  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    cdk.Tags.of(this).add('workstream', 'scribe');
    cdk.Tags.of(this).add('unit', 'SC-0');

    const scribeLogGroup = new logs.LogGroup(this, 'ScribeLogGroup', {
      retention: logs.RetentionDays.ONE_MONTH,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
    });

    const scribeLambdaRole = new iam.Role(this, 'ScribeLambdaRole', {
      assumedBy: new iam.ServicePrincipal('lambda.amazonaws.com'),
      description: 'Least-privilege execution role for DocPedia Scribe Lambda (SC-0)',
    });
    scribeLogGroup.grantWrite(scribeLambdaRole);

    const scribeLambda = new lambda.Function(this, 'ScribeHealthFunction', {
      runtime: lambda.Runtime.PYTHON_3_12,
      architecture: lambda.Architecture.X86_64,
      handler: 'docpedia_scribe.lambda_handler.handler',
      role: scribeLambdaRole,
      logGroup: scribeLogGroup,
      memorySize: 256,
      timeout: cdk.Duration.seconds(10),
      description: 'DocPedia Scribe SC-0 FastAPI health endpoint via Mangum',
      code: lambda.Code.fromAsset(path.join(__dirname, '../../services/scribe'), {
        exclude: [
          '.venv',
          '**/.venv',
          '**/.venv/**',
          '__pycache__',
          '**/__pycache__',
          '.pytest_cache',
          '**/.pytest_cache',
          '.ruff_cache',
          '**/.ruff_cache',
          'tests',
          '**/tests',
          '*.egg-info',
          '**/*.egg-info',
        ],
        bundling: {
          image: cdk.DockerImage.fromRegistry(SAM_BUILD_IMAGE),
          platform: 'linux/amd64',
          command: [
            'bash',
            '-c',
            [
              'pip install --no-cache-dir --timeout 120 --retries 10 fastapi==0.165.2 mangum==0.22.0 pydantic==2.14.4 -t /asset-output',
              'mkdir -p /asset-output/docpedia_scribe',
              'cp docpedia_scribe/*.py /asset-output/docpedia_scribe/',
            ].join(' && '),
          ],
        },
      }),
    });

    const httpApi = new apigwv2.HttpApi(this, 'ScribeHttpApi', {
      apiName: 'docpedia-scribe-dev-http-api',
      description: 'DocPedia Scribe SC-0 HTTP API (health endpoint only)',
      createDefaultStage: false,
    });

    httpApi.addStage('DefaultStage', {
      autoDeploy: true,
      throttle: {
        rateLimit: 5,
        burstLimit: 10,
      },
    });

    const scribeIntegration = new HttpLambdaIntegration(
      'ScribeHealthIntegration',
      scribeLambda,
    );

    httpApi.addRoutes({
      path: '/scribe/v0/health',
      methods: [apigwv2.HttpMethod.GET],
      integration: scribeIntegration,
    });

    this.httpApiUrl = new cdk.CfnOutput(this, 'ScribeHttpApiUrl', {
      value: httpApi.apiEndpoint,
      description: 'DocPedia Scribe HTTP API URL',
    });
  }
}
