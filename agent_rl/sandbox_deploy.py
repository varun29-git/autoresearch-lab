"""Provision exactly one approved CPU sandbox, with restricted inbound access.

All requests, approvals and deployment receipts live outside the source tree.
This creates no GPU resource and contains no training launch command.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
from pathlib import Path
import subprocess


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--specification', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--region', required=True)
    parser.add_argument('--ami', required=True)
    parser.add_argument('--subnet', required=True)
    parser.add_argument('--vpc', required=True)
    parser.add_argument('--ssh-key', required=True)
    parser.add_argument('--control-ip', required=True)
    parser.add_argument('--trainer-ip', required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(argv)
    path = Path(args.specification)
    spec = json.loads(path.read_text())
    if spec.get('approved') is not True or spec['instance']['type'] != 'm7i.8xlarge':
        raise ValueError('approved m7i.8xlarge specification required')
    controls = str(ipaddress.ip_address(args.control_ip)) + '/32'
    trainer = str(ipaddress.ip_address(args.trainer_ip)) + '/32'
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    request = dict(ImageId=args.ami, InstanceType='m7i.8xlarge', MinCount=1, MaxCount=1,
                   ClientToken='ci1-sandbox-' + config_hash[:32],
                   KeyName='ci1-agent-sandbox-control',
                   NetworkInterfaces=[dict(DeviceIndex=0, SubnetId=args.subnet,
                                           AssociatePublicIpAddress=True, Groups=[])],
                   BlockDeviceMappings=[dict(DeviceName='/dev/sda1', Ebs=dict(
                       VolumeSize=500, VolumeType='gp3', Encrypted=True, DeleteOnTermination=True))],
                   MetadataOptions=dict(HttpTokens='required', HttpPutResponseHopLimit=1),
                   InstanceInitiatedShutdownBehavior='stop',
                   TagSpecifications=[dict(ResourceType='instance', Tags=[
                       dict(Key='Name', Value='ci1-agent-sandbox-20261202'),
                       dict(Key='Purpose', Value='approved-cpu-agent-environment'),
                       dict(Key='ApprovalSHA256', Value=config_hash)])])
    (out/'ec2-request.json').write_text(json.dumps(request, indent=2)+'\n')
    if not args.apply:
        print('Prepared request; no AWS resources created.')
        return
    import boto3
    ec2 = boto3.Session(profile_name=args.profile, region_name=args.region).client('ec2')
    existing = ec2.describe_instances(Filters=[
        dict(Name='tag:Name', Values=['ci1-agent-sandbox-20261202']),
        dict(Name='instance-state-name', Values=['pending', 'running', 'stopping', 'stopped'])])
    found = [i for r in existing['Reservations'] for i in r['Instances']]
    if found:
        if len(found) != 1 or dict((t['Key'], t['Value']) for t in found[0].get('Tags', [])) .get('ApprovalSHA256') != config_hash:
            raise ValueError('existing sandbox differs; refusing duplicate capacity')
        instance = found[0]
    else:
        public_key = subprocess.check_output(['ssh-keygen', '-y', '-f', args.ssh_key]).strip()
        keys = ec2.describe_key_pairs(Filters=[dict(Name='key-name', Values=[request['KeyName']])])['KeyPairs']
        if not keys:
            ec2.import_key_pair(KeyName=request['KeyName'], PublicKeyMaterial=public_key)
        groups = ec2.describe_security_groups(Filters=[dict(Name='group-name', Values=['ci1-agent-sandbox-20261202']),
                                                       dict(Name='vpc-id', Values=[args.vpc])])['SecurityGroups']
        if groups:
            group = groups[0]['GroupId']
            expected = {(22, controls), (443, controls), (443, trainer)}
            actual = {(p.get('FromPort'), r['CidrIp']) for p in groups[0]['IpPermissions'] for r in p.get('IpRanges', [])}
            if actual != expected:
                raise ValueError('existing sandbox security group differs')
        else:
            group = ec2.create_security_group(GroupName='ci1-agent-sandbox-20261202',
                Description='Approved CPU sandbox; only control SSH and trainer TLS', VpcId=args.vpc)['GroupId']
            ec2.authorize_security_group_ingress(GroupId=group, IpPermissions=[
                dict(IpProtocol='tcp', FromPort=22, ToPort=22, IpRanges=[dict(CidrIp=controls)]),
                dict(IpProtocol='tcp', FromPort=443, ToPort=443,
                     IpRanges=[dict(CidrIp=cidr) for cidr in sorted({controls, trainer})])])
        request['NetworkInterfaces'][0]['Groups'] = [group]
        (out/'ec2-request.json').write_text(json.dumps(request, indent=2)+'\n')
        instance = ec2.run_instances(**request)['Instances'][0]
    receipt = dict(instance_id=instance['InstanceId'], region=args.region,
                   state=instance['State']['Name'], specification_sha256=config_hash,
                   training_started=False)
    (out/'deployment.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
