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

import static com.nvidia.nvcf.service.worker.WorkerNotaryService.INSTANCE_BINDING_COUNTER;
import static com.nvidia.nvcf.service.worker.WorkerNotaryService.MESG_INSTANCE_NOT_BOUND;
import static com.nvidia.nvcf.service.worker.WorkerNotaryService.MESG_IPS_REQUIRED;
import static com.nvidia.nvcf.service.worker.WorkerNotaryService.MESG_UNKNOWN_IPS;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.nvcf.icms.client.IcmsStubService.DescribeInstancesResponse.Instance;
import com.nvidia.nvcf.persistence.function.entity.FunctionDeploymentEntity;
import com.nvidia.nvcf.service.function.FunctionDeploymentLookupService;
import com.nvidia.nvcf.service.function.FunctionLookupService;
import com.nvidia.nvcf.service.token.client.NotaryClient;
import com.nvidia.nvcf.service.worker.WorkerNotaryService.InstanceBindingMode;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import java.util.List;
import java.util.Optional;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

class WorkerNotaryServiceTest {

    private static final UUID FUNCTION_ID = UUID.randomUUID();
    private static final UUID VERSION_ID = UUID.randomUUID();
    private static final UUID DEPLOYMENT_ID = UUID.randomUUID();
    private static final String INSTANCE_ID = "instance-1";
    private static final List<String> INSTANCE_IPS = List.of("10.0.0.1", "10.0.0.2");
    private static final String ASSERTION = "instance-assertion";

    private final NotaryClient notaryClient = mock(NotaryClient.class);
    private final FunctionDeploymentLookupService functionDeploymentLookupService =
            mock(FunctionDeploymentLookupService.class);
    private final SimpleMeterRegistry meterRegistry = new SimpleMeterRegistry();

    private WorkerNotaryService service(InstanceBindingMode mode) {
        var deployment = mock(FunctionDeploymentEntity.class);
        when(deployment.getDeploymentId()).thenReturn(DEPLOYMENT_ID);
        when(notaryClient.issueInstanceCredentialAssertionToken(
                any(), any(), any(), any())).thenReturn(ASSERTION);
        when(functionDeploymentLookupService.lookupDeploymentByVersionId(VERSION_ID))
                .thenReturn(Optional.of(deployment));
        return new WorkerNotaryService(notaryClient, mock(FunctionLookupService.class),
                                       functionDeploymentLookupService, meterRegistry, mode);
    }

    private static Instance instance(UUID deploymentId) {
        return Instance.builder()
                .instanceId(INSTANCE_ID)
                .instanceIps(INSTANCE_IPS)
                .deploymentId(deploymentId)
                .build();
    }

    private static String notBound() {
        return MESG_INSTANCE_NOT_BOUND.formatted(FUNCTION_ID, VERSION_ID, INSTANCE_ID);
    }

    private double count(String outcome) {
        return meterRegistry.counter(INSTANCE_BINDING_COUNTER, "outcome", outcome).count();
    }

    @Test
    void issuesAssertionForInstanceOfTheVersionsDeployment() {
        var service = service(InstanceBindingMode.ENFORCE);

        assertThat(service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(DEPLOYMENT_ID), INSTANCE_IPS))
                .isEqualTo(ASSERTION);
        assertThat(count("matched")).isEqualTo(1);
    }

    @Test
    void enforceRejectsInstanceOfAnotherDeployment() {
        var service = service(InstanceBindingMode.ENFORCE);

        assertThatThrownBy(() -> service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(UUID.randomUUID()), INSTANCE_IPS))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(notBound());
        assertThat(count("mismatched")).isEqualTo(1);
        verify(notaryClient, never()).issueInstanceCredentialAssertionToken(
                any(), any(), any(), any());
    }

    @Test
    void enforceRejectsInstanceWithoutDeployment() {
        var service = service(InstanceBindingMode.ENFORCE);

        assertThatThrownBy(() -> service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(null), INSTANCE_IPS))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(notBound());
        assertThat(count("missing_instance_deployment")).isEqualTo(1);
    }

    @Test
    void enforceRejectsVersionWithoutDeployment() {
        var service = service(InstanceBindingMode.ENFORCE);
        when(functionDeploymentLookupService.lookupDeploymentByVersionId(VERSION_ID))
                .thenReturn(Optional.empty());

        assertThatThrownBy(() -> service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(DEPLOYMENT_ID), INSTANCE_IPS))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(notBound());
        assertThat(count("missing_version_deployment")).isEqualTo(1);
    }

    // An empty setting arrives as null and must enforce, like an unset one.
    @Test
    void emptyModeRejectsInstanceOfAnotherDeployment() {
        var service = service(null);

        assertThatThrownBy(() -> service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(UUID.randomUUID()), INSTANCE_IPS))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(notBound());
        verify(notaryClient, never()).issueInstanceCredentialAssertionToken(
                any(), any(), any(), any());
    }

    @Test
    void auditIssuesAssertionAndCountsWhatEnforceWouldReject() {
        var service = service(InstanceBindingMode.AUDIT);

        assertThat(service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(UUID.randomUUID()), INSTANCE_IPS))
                .isEqualTo(ASSERTION);
        assertThat(service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(null), INSTANCE_IPS))
                .isEqualTo(ASSERTION);
        assertThat(count("mismatched")).isEqualTo(1);
        assertThat(count("missing_instance_deployment")).isEqualTo(1);
    }

    @Test
    void offIssuesAssertionWithoutCheckingTheDeployment() {
        var service = service(InstanceBindingMode.OFF);

        assertThat(service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(UUID.randomUUID()), INSTANCE_IPS))
                .isEqualTo(ASSERTION);
        verifyNoInteractions(functionDeploymentLookupService);
        assertThat(count("mismatched")).isZero();
    }

    @ParameterizedTest
    @EnumSource(InstanceBindingMode.class)
    void rejectsRequestWithoutIpsInEveryMode(InstanceBindingMode mode) {
        var service = service(mode);

        assertThatThrownBy(() -> service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(DEPLOYMENT_ID), List.of()))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(MESG_IPS_REQUIRED.formatted(FUNCTION_ID, VERSION_ID));
        verifyNoInteractions(functionDeploymentLookupService);
    }

    @Test
    void rejectsIpsTheInstanceDoesNotHave() {
        var service = service(InstanceBindingMode.ENFORCE);

        assertThatThrownBy(() -> service.validateAndIssueInstanceAssertion(
                FUNCTION_ID, VERSION_ID, instance(DEPLOYMENT_ID), List.of("10.0.0.9")))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(MESG_UNKNOWN_IPS.formatted(FUNCTION_ID, VERSION_ID));
    }

    @Test
    void registersEveryOutcomeCounterAtZero() {
        service(InstanceBindingMode.ENFORCE);

        assertThat(meterRegistry.find(INSTANCE_BINDING_COUNTER).counters())
                .hasSize(4)
                .allSatisfy(counter -> assertThat(counter.count()).isZero());
    }
}
