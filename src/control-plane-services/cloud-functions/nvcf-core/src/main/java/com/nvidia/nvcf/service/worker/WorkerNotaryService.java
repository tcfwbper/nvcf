/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.nvidia.nvcf.service.worker;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.nvcf.icms.client.IcmsStubService.DescribeInstancesResponse.Instance;
import com.nvidia.nvcf.persistence.function.entity.FunctionDeploymentEntity;
import com.nvidia.nvcf.service.function.FunctionDeploymentLookupService;
import com.nvidia.nvcf.service.function.FunctionLookupService;
import com.nvidia.nvcf.service.token.client.NotaryClient;
import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.MeterRegistry;
import java.util.EnumMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.lang3.StringUtils;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

@Slf4j
@Service
public class WorkerNotaryService {

    static final String INSTANCE_BINDING_COUNTER =
            "nvcf_cloud_functions_worker_instance_binding_total";
    public static final String MESG_IPS_REQUIRED =
            "Function id '%s', version '%s': Instance IPs are required";
    public static final String MESG_UNKNOWN_IPS =
            "Function id '%s', version '%s': Unknown IPs in request";
    public static final String MESG_INSTANCE_NOT_BOUND =
            "Function id '%s', version '%s': Instance '%s' does not belong to the function version";

    // How an instance credential request is checked against the deployment of the worker's
    // function version. AUDIT logs and counts what ENFORCE would reject, and OFF skips the check.
    public enum InstanceBindingMode { OFF, AUDIT, ENFORCE }

    // Result of comparing the instance's deployment with the function version's deployment.
    enum InstanceBinding {
        MATCHED("matched"),
        MISSING_INSTANCE_DEPLOYMENT("missing_instance_deployment"),
        MISSING_VERSION_DEPLOYMENT("missing_version_deployment"),
        MISMATCHED("mismatched");

        final String tag;

        InstanceBinding(String tag) {
            this.tag = tag;
        }
    }

    private final NotaryClient notaryClient;
    private final FunctionLookupService functionLookupService;
    private final FunctionDeploymentLookupService functionDeploymentLookupService;
    private final InstanceBindingMode instanceBindingMode;
    private final Map<InstanceBinding, Counter> instanceBindingCounters =
            new EnumMap<>(InstanceBinding.class);

    // instanceBindingMode should stay ENFORCE. Use AUDIT to find instances that would be rejected
    // before enforcing, and OFF only as an emergency switch: both apply to every function. An
    // empty setting arrives as null and is treated as ENFORCE, like an unset one.
    public WorkerNotaryService(
            NotaryClient notaryClient,
            FunctionLookupService functionLookupService,
            FunctionDeploymentLookupService functionDeploymentLookupService,
            MeterRegistry meterRegistry,
            @Value("${nvcf.worker.instance-credentials.instance-binding:enforce}")
            InstanceBindingMode instanceBindingMode) {
        this.notaryClient = notaryClient;
        this.functionLookupService = functionLookupService;
        this.functionDeploymentLookupService = functionDeploymentLookupService;
        this.instanceBindingMode =
                Objects.requireNonNullElse(instanceBindingMode, InstanceBindingMode.ENFORCE);
        for (var binding : InstanceBinding.values()) {
            instanceBindingCounters.put(binding, meterRegistry.counter(
                    INSTANCE_BINDING_COUNTER, "outcome", binding.tag));
        }
    }

    public String validateAndIssueInstanceAssertion(
            UUID functionId,
            UUID functionVersionId,
            Instance instance,
            List<String> ipsList) {
        var instanceId = instance.getInstanceId();
        if (ipsList.isEmpty()) {
            var mesg = MESG_IPS_REQUIRED.formatted(functionId, functionVersionId);
            log.error(mesg);
            throw new ForbiddenException(mesg);
        }
        var containsAll = new HashSet<>(instance.getInstanceIps()).containsAll(ipsList);
        if (!containsAll) {
            var mesg = MESG_UNKNOWN_IPS.formatted(functionId, functionVersionId);
            log.error(mesg);
            throw new ForbiddenException(mesg);
        }
        checkInstanceBinding(functionId, functionVersionId, instance);
        return notaryClient.issueInstanceCredentialAssertionToken(functionId,
                                                           functionVersionId,
                                                           instanceId,
                                                           ipsList);
    }

    private void checkInstanceBinding(UUID functionId, UUID functionVersionId, Instance instance) {
        if (instanceBindingMode == InstanceBindingMode.OFF) {
            return;
        }
        var binding = instanceBinding(functionVersionId, instance);
        instanceBindingCounters.get(binding).increment();
        if (binding == InstanceBinding.MATCHED) {
            return;
        }
        var mesg = MESG_INSTANCE_NOT_BOUND.formatted(
                functionId, functionVersionId, instance.getInstanceId());
        if (instanceBindingMode == InstanceBindingMode.ENFORCE) {
            log.error(mesg);
            throw new ForbiddenException(mesg);
        }
        log.warn(mesg);
    }

    private InstanceBinding instanceBinding(UUID functionVersionId, Instance instance) {
        var instanceDeploymentId = instance.getDeploymentId();
        if (instanceDeploymentId == null) {
            return InstanceBinding.MISSING_INSTANCE_DEPLOYMENT;
        }
        var versionDeploymentId = functionDeploymentLookupService
                .lookupDeploymentByVersionId(functionVersionId)
                .map(FunctionDeploymentEntity::getDeploymentId)
                .orElse(null);
        if (versionDeploymentId == null) {
            return InstanceBinding.MISSING_VERSION_DEPLOYMENT;
        }
        return instanceDeploymentId.equals(versionDeploymentId)
                ? InstanceBinding.MATCHED
                : InstanceBinding.MISMATCHED;
    }

    public String issueSecretsAssertion(UUID functionId, UUID versionId) {
        var functionEntity = functionLookupService
                .lookupUsingFunctionIdAndVersionIdOrThrow(functionId, versionId);
        var accountTelemetrySecretsPresent = accountTelemetrySecretsPresent(functionId, versionId);
        var functionSecretsPresent = functionEntity.hasSecrets();
        var ncaId = functionEntity.getNcaId();
        var telemetries = functionEntity.getTelemetries();
        if (accountTelemetrySecretsPresent && functionSecretsPresent) {
            return notaryClient.issueSecretPathsAssertionToken(
                    ncaId,
                    functionId,
                    versionId,
                    telemetries);
        } else if (accountTelemetrySecretsPresent) {
            return notaryClient.issueSecretPathsAssertionToken(ncaId, telemetries);
        } else if (functionSecretsPresent) {
            return notaryClient.issueSecretPathsAssertionToken(functionId, versionId);
        }

        return StringUtils.EMPTY;
    }

    public String issueFunctionMetadataAssertion(
            String ncaId,
            UUID functionId,
            UUID functionVersionId) {
        return notaryClient.issueFunctionMetadataAssertionToken(ncaId,
                                                                functionId,
                                                                functionVersionId);
    }

    private boolean accountTelemetrySecretsPresent(UUID functionId, UUID versionId) {
        var functionEntity = functionLookupService
                .lookupUsingFunctionIdAndVersionIdOrThrow(functionId, versionId);
        return functionEntity.getTelemetries() != null;
    }

}
