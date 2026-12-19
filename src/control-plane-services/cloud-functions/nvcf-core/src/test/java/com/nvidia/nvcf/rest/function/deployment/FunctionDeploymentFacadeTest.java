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
package com.nvidia.nvcf.rest.function.deployment;

import static com.nvidia.nvcf.rest.function.deployment.FunctionDeploymentFacade.MESG_CREATE_DEPLOYMENT_DISABLED;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.nvcf.configuration.AccountGate;
import com.nvidia.nvcf.service.function.FunctionAuditService;
import com.nvidia.nvcf.service.function.FunctionDeploymentService;
import com.nvidia.nvcf.service.function.GpuSpecificationService;
import java.util.Set;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.security.core.Authentication;

class FunctionDeploymentFacadeTest {

    private static final String ENABLED_ACCOUNT = "enabled-account";
    private static final String OTHER_ACCOUNT = "other-account";

    private final FunctionAuditService functionAuditService = mock(FunctionAuditService.class);
    private final FunctionDeploymentService functionDeploymentService =
            mock(FunctionDeploymentService.class);

    @Test
    void disabledRejectsEveryAccount() {
        var facade = facade(false, Set.of());

        assertRejected(facade, ENABLED_ACCOUNT);
        assertRejected(facade, OTHER_ACCOUNT);
    }

    @Test
    void enabledWithoutAccountsAllowsEveryAccount() {
        var facade = facade(true, Set.of());

        assertAllowed(facade, ENABLED_ACCOUNT);
        assertAllowed(facade, OTHER_ACCOUNT);
    }

    @Test
    void enabledWithAccountsAllowsOnlyThoseAccounts() {
        var facade = facade(true, Set.of(ENABLED_ACCOUNT));

        assertAllowed(facade, ENABLED_ACCOUNT);
        assertRejected(facade, OTHER_ACCOUNT);
    }

    @Test
    void disabledWithAccountsRejectsListedAccount() {
        var facade = facade(false, Set.of(ENABLED_ACCOUNT));

        assertRejected(facade, ENABLED_ACCOUNT);
    }

    private FunctionDeploymentFacade facade(boolean enabled, Set<String> enabledAccounts) {
        return new FunctionDeploymentFacade(functionAuditService,
                                            functionDeploymentService,
                                            mock(GpuSpecificationService.class),
                                            gate(enabled, enabledAccounts));
    }

    private void assertAllowed(FunctionDeploymentFacade facade, String ncaId) {
        create(facade, ncaId);
        verify(functionDeploymentService).createFunctionDeployment(
                eq(ncaId), any(), any(), any(), any(), any());
    }

    private void assertRejected(FunctionDeploymentFacade facade, String ncaId) {
        assertThatThrownBy(() -> create(facade, ncaId))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(MESG_CREATE_DEPLOYMENT_DISABLED.formatted(ncaId));
        verify(functionDeploymentService, never()).createFunctionDeployment(
                eq(ncaId), any(), any(), any(), any(), any());
    }

    private static void create(FunctionDeploymentFacade facade, String ncaId) {
        facade.createFunctionDeployment(ncaId,
                                        UUID.randomUUID(),
                                        UUID.randomUUID(),
                                        null,
                                        new MockHttpServletRequest(),
                                        mock(Authentication.class));
    }

    private static AccountGate gate(boolean enabled, Set<String> enabledAccounts) {
        var gate = new AccountGate();
        gate.setEnabled(enabled);
        gate.setEnabledAccounts(enabledAccounts);
        return gate;
    }
}
