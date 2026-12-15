import * as cdk from 'aws-cdk-lib/core';
import { Construct } from 'constructs';
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as logs from 'aws-cdk-lib/aws-logs';
import * as rds from 'aws-cdk-lib/aws-rds';

export class DocPediaDataStack extends cdk.Stack {
  public readonly cluster: rds.DatabaseCluster;
  public readonly dataApiPolicy: iam.ManagedPolicy;

  override get availabilityZones(): string[] {
    return ['ap-south-1a', 'ap-south-1b'];
  }

  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    const dbName = 'docpedia';

    // Isolated-only VPC: zero NAT Gateways, zero Internet Gateway, zero public/egress subnets.
    // Database access is exclusively via HTTPS RDS Data API.
    const dataVpc = new ec2.Vpc(this, 'DocPediaDataVpc', {
      vpcName: 'docpedia-data-vpc',
      maxAzs: 2,
      natGateways: 0,
      subnetConfiguration: [
        {
          name: 'isolated',
          subnetType: ec2.SubnetType.PRIVATE_ISOLATED,
          cidrMask: 24,
        },
      ],
    });

    // Zero-network-access security group (no ingress rules, no outbound traffic).
    const restrictSgProvider = this.node.children.find((child) =>
      child.node.id.startsWith('Custom::VpcRestrictDefaultSG'),
    );
    const restrictSgHandler = restrictSgProvider?.node
      .findAll()
      .find(
        (child): child is cdk.CfnResource =>
          cdk.CfnResource.isCfnResource(child) &&
          child.cfnResourceType === 'AWS::Lambda::Function',
      );
    if (restrictSgHandler) {
      const restrictSgLogGroup = new logs.LogGroup(
        this,
        'VpcRestrictDefaultSgLogGroup',
        {
          retention: logs.RetentionDays.ONE_MONTH,
          removalPolicy: cdk.RemovalPolicy.DESTROY,
        },
      );
      restrictSgHandler.addPropertyOverride('LoggingConfig', {
        LogGroup: restrictSgLogGroup.logGroupName,
      });
    }

    const clusterSecurityGroup = new ec2.SecurityGroup(
      this,
      'DocPediaDataClusterSg',
      {
        vpc: dataVpc,
        description:
          'Closed security group for DocPedia Aurora PostgreSQL (Data API only)',
        allowAllOutbound: false,
      },
    );

    // Aurora PostgreSQL Serverless v2 (16.13, highest non-limitless 16.x enum in aws-cdk-lib 2.278.0)
    // Scale-to-zero auto-pause (0-2 ACU, 30 min idle pause) + Aurora Standard storage.
    this.cluster = new rds.DatabaseCluster(this, 'DocPediaAuroraCluster', {
      engine: rds.DatabaseClusterEngine.auroraPostgres({
        version: rds.AuroraPostgresEngineVersion.VER_16_13,
      }),
      writer: rds.ClusterInstance.serverlessV2('writer', {
        enablePerformanceInsights: false,
        publiclyAccessible: false,
      }),
      serverlessV2MinCapacity: 0,
      serverlessV2MaxCapacity: 2,
      serverlessV2AutoPauseDuration: cdk.Duration.minutes(30),
      enableDataApi: true,
      credentials: rds.Credentials.fromGeneratedSecret('docpedia_admin'),
      defaultDatabaseName: dbName,
      storageEncrypted: true,
      storageType: rds.DBClusterStorageType.AURORA,
      deletionProtection: true,
      removalPolicy: cdk.RemovalPolicy.SNAPSHOT,
      backup: {
        retention: cdk.Duration.days(7),
      },
      copyTagsToSnapshot: true,
      enablePerformanceInsights: false,
      vpc: dataVpc,
      vpcSubnets: {
        subnetType: ec2.SubnetType.PRIVATE_ISOLATED,
      },
      securityGroups: [clusterSecurityGroup],
    });

    if (!this.cluster.secret) {
      throw new Error(
        'Expected DatabaseCluster to create a Secrets Manager secret for docpedia_admin.',
      );
    }

    // Standalone least-privilege IAM Managed Policy (unattached until Phase 2 runtime stacks)
    this.dataApiPolicy = new iam.ManagedPolicy(this, 'DocPediaDataApiAccess', {
      managedPolicyName: 'DocPediaDataApiAccess',
      description:
        'Least-privilege RDS Data API and DB secret access for DocPedia Aurora cluster',
      statements: [
        new iam.PolicyStatement({
          effect: iam.Effect.ALLOW,
          actions: [
            'rds-data:ExecuteStatement',
            'rds-data:BatchExecuteStatement',
            'rds-data:BeginTransaction',
            'rds-data:CommitTransaction',
            'rds-data:RollbackTransaction',
          ],
          resources: [this.cluster.clusterArn],
        }),
        new iam.PolicyStatement({
          effect: iam.Effect.ALLOW,
          actions: ['secretsmanager:GetSecretValue'],
          resources: [this.cluster.secret.secretArn],
        }),
      ],
    });

    new cdk.CfnOutput(this, 'DocPediaDataClusterArn', {
      value: this.cluster.clusterArn,
      exportName: 'DocPediaDataClusterArn',
      description: 'ARN of the DocPedia Aurora PostgreSQL Serverless v2 cluster',
    });

    new cdk.CfnOutput(this, 'DocPediaDataSecretArn', {
      value: this.cluster.secret.secretArn,
      exportName: 'DocPediaDataSecretArn',
      description: 'ARN of the Secrets Manager secret for DocPedia Aurora admin',
    });

    new cdk.CfnOutput(this, 'DocPediaDataDbName', {
      value: dbName,
      exportName: 'DocPediaDataDbName',
      description: 'Default database name for DocPedia pgvector corpus',
    });

    new cdk.CfnOutput(this, 'DocPediaDataApiPolicyArn', {
      value: this.dataApiPolicy.managedPolicyArn,
      exportName: 'DocPediaDataApiPolicyArn',
      description: 'ARN of standalone DocPediaDataApiAccess IAM Managed Policy',
    });
  }
}
