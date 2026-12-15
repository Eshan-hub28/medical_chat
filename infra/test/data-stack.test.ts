import * as cdk from 'aws-cdk-lib/core';
import { Match, Template } from 'aws-cdk-lib/assertions';
import { DocPediaDataStack } from '../lib/data-stack';

function synthesizeDataTemplate(): Template {
  const app = new cdk.App({
    context: {
      owner: 'eshan',
      '@aws-cdk/aws-ec2:restrictDefaultSecurityGroup': true,
    },
  });

  const stack = new DocPediaDataStack(app, 'DocPediaDataTestStack', {
    env: {
      account: '718205845785',
      region: 'ap-south-1',
    },
    tags: {
      project: 'docpedia',
      env: 'dev',
      owner: String(app.node.tryGetContext('owner') ?? 'eshan'),
    },
  });

  return Template.fromStack(stack);
}

describe('DocPediaDataStack (Aurora PostgreSQL Serverless v2 + RDS Data API)', () => {
  const template = synthesizeDataTemplate();

  test('1. configures Aurora PostgreSQL 16.x DBCluster with Data API, 0-2 ACU 30m auto-pause, encryption, deletion protection, 7d backup', () => {
    template.hasResourceProperties('AWS::RDS::DBCluster', {
      Engine: 'aurora-postgresql',
      EngineVersion: Match.stringLikeRegexp('^16\\.'),
      EnableHttpEndpoint: true,
      StorageEncrypted: true,
      DeletionProtection: true,
      BackupRetentionPeriod: 7,
      DatabaseName: 'docpedia',
      StorageType: 'aurora',
      CopyTagsToSnapshot: true,
      ServerlessV2ScalingConfiguration: {
        MinCapacity: 0,
        MaxCapacity: 2,
        SecondsUntilAutoPause: 1800,
      },
    });
  });

  test('2. provisions exactly one db.serverless writer instance and it is not publicly accessible', () => {
    template.resourceCountIs('AWS::RDS::DBInstance', 1);
    template.hasResourceProperties('AWS::RDS::DBInstance', {
      DBInstanceClass: 'db.serverless',
      PubliclyAccessible: false,
    });
  });

  test('3. deploys zero NAT Gateways, zero Internet Gateways, and zero EIPs', () => {
    template.resourceCountIs('AWS::EC2::NatGateway', 0);
    template.resourceCountIs('AWS::EC2::InternetGateway', 0);
    template.resourceCountIs('AWS::EC2::EIP', 0);
  });

  test('4. prohibits any security group ingress from 0.0.0.0/0 or ::/0', () => {
    const sgs = template.findResources('AWS::EC2::SecurityGroup');
    for (const [logicalId, resource] of Object.entries(sgs)) {
      const ingressList = resource.Properties?.SecurityGroupIngress ?? [];
      for (const rule of ingressList) {
        expect({ logicalId, cidr: rule.CidrIp }).not.toEqual({
          logicalId,
          cidr: '0.0.0.0/0',
        });
        expect({ logicalId, cidrIpv6: rule.CidrIpv6 }).not.toEqual({
          logicalId,
          cidrIpv6: '::/0',
        });
      }
    }

    const ingressResources = template.findResources(
      'AWS::EC2::SecurityGroupIngress',
    );
    for (const [logicalId, resource] of Object.entries(ingressResources)) {
      expect({ logicalId, cidr: resource.Properties?.CidrIp }).not.toEqual({
        logicalId,
        cidr: '0.0.0.0/0',
      });
      expect({
        logicalId,
        cidrIpv6: resource.Properties?.CidrIpv6,
      }).not.toEqual({
        logicalId,
        cidrIpv6: '::/0',
      });
    }
  });

  test('5. creates unattached DocPediaDataApiAccess managed policy with exact 5 rds-data actions and secretsmanager:GetSecretValue', () => {
    template.hasResourceProperties('AWS::IAM::ManagedPolicy', {
      ManagedPolicyName: 'DocPediaDataApiAccess',
      Roles: Match.absent(),
      Users: Match.absent(),
      Groups: Match.absent(),
      PolicyDocument: {
        Statement: [
          {
            Effect: 'Allow',
            Action: [
              'rds-data:ExecuteStatement',
              'rds-data:BatchExecuteStatement',
              'rds-data:BeginTransaction',
              'rds-data:CommitTransaction',
              'rds-data:RollbackTransaction',
            ],
            Resource: Match.not(Match.stringLikeRegexp('\\*')),
          },
          {
            Effect: 'Allow',
            Action: 'secretsmanager:GetSecretValue',
            Resource: Match.not(Match.stringLikeRegexp('\\*')),
          },
        ],
      },
    });
  });

  test('6. enforces strict zero wildcard Resource "*" across all IAM policies, managed policies, and inline role policies', () => {
    const assertNoWildcardResource = (
      ownerId: string,
      statements: Array<{ Resource?: unknown }>,
    ) => {
      for (const stmt of statements) {
        const resources = Array.isArray(stmt.Resource)
          ? stmt.Resource
          : [stmt.Resource];
        for (const res of resources) {
          expect({ ownerId, resource: res }).not.toEqual({
            ownerId,
            resource: '*',
          });
          if (typeof res === 'string') {
            expect({ ownerId, resource: res }).not.toEqual(
              expect.objectContaining({ resource: expect.stringContaining('*') }),
            );
          }
        }
      }
    };

    const iamPolicies = template.findResources('AWS::IAM::Policy');
    for (const [logicalId, resource] of Object.entries(iamPolicies)) {
      assertNoWildcardResource(
        logicalId,
        resource.Properties?.PolicyDocument?.Statement ?? [],
      );
    }

    const managedPolicies = template.findResources('AWS::IAM::ManagedPolicy');
    for (const [logicalId, resource] of Object.entries(managedPolicies)) {
      assertNoWildcardResource(
        logicalId,
        resource.Properties?.PolicyDocument?.Statement ?? [],
      );
    }

    const roles = template.findResources('AWS::IAM::Role');
    for (const [logicalId, resource] of Object.entries(roles)) {
      for (const inlinePolicy of resource.Properties?.Policies ?? []) {
        assertNoWildcardResource(
          logicalId,
          inlinePolicy.PolicyDocument?.Statement ?? [],
        );
      }
    }
  });

  test('7. sets 30-day retention LogGroup on VpcRestrictDefaultSG provider Lambda without altering cluster 16.13 properties', () => {
    template.hasResourceProperties('AWS::Logs::LogGroup', {
      RetentionInDays: 30,
      LogGroupName: Match.absent(),
    });

    template.hasResource('AWS::Logs::LogGroup', {
      DeletionPolicy: 'Delete',
      UpdateReplacePolicy: 'Delete',
    });

    template.hasResourceProperties('AWS::Lambda::Function', {
      Description: Match.stringLikeRegexp('VPC default security group'),
      LoggingConfig: {
        LogGroup: {
          Ref: Match.stringLikeRegexp('^VpcRestrictDefaultSgLogGroup'),
        },
      },
    });

    template.hasResourceProperties('AWS::RDS::DBCluster', {
      DeletionProtection: true,
      Engine: 'aurora-postgresql',
      EngineVersion: '16.13',
    });
  });
});
