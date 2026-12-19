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
package com.nvidia.nvcf.configuration;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.HashMap;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.boot.autoconfigure.AutoConfigurations;
import org.springframework.boot.autoconfigure.context.ConfigurationPropertiesAutoConfiguration;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;
import org.springframework.cloud.autoconfigure.ConfigurationPropertiesRebinderAutoConfiguration;
import org.springframework.cloud.autoconfigure.RefreshAutoConfiguration;
import org.springframework.cloud.context.refresh.ContextRefresher;
import org.springframework.core.env.MapPropertySource;

// Binds the functionDeploymentGate bean through AccountGateConfiguration, as the application does.
class AccountGateTest {

    private static final String BEAN = "functionDeploymentGate";
    private static final String PREFIX = "nvcf.function-deployments";
    private static final String OVERRIDES_SOURCE = "account-gate-overrides";

    // The property source below wraps this map, so mutating it changes the environment.
    private static final Map<String, Object> OVERRIDES = new HashMap<>();

    private final ApplicationContextRunner runner = new ApplicationContextRunner()
            .withConfiguration(AutoConfigurations.of(
                    ConfigurationPropertiesAutoConfiguration.class,
                    RefreshAutoConfiguration.class,
                    ConfigurationPropertiesRebinderAutoConfiguration.class))
            .withUserConfiguration(AccountGateConfiguration.class)
            .withInitializer(context -> context.getEnvironment().getPropertySources()
                    .addFirst(new MapPropertySource(OVERRIDES_SOURCE, OVERRIDES)))
            // copyEnvironment() keeps only default sources, so the overrides must be retained.
            .withPropertyValues("spring.cloud.refresh.additional-property-sources-to-retain="
                    + OVERRIDES_SOURCE);

    @BeforeEach
    void resetOverrides() {
        OVERRIDES.clear();
        // A refresh needs these, as in the running service.
        OVERRIDES.put("spring.application.name", "account-gate-test");
        OVERRIDES.put("spring.profiles.active", "test");
    }

    @Test
    void bindsYamlListOfAccounts() {
        OVERRIDES.put(PREFIX + ".enabled-accounts[0]", "account-a");
        OVERRIDES.put(PREFIX + ".enabled-accounts[1]", "account-b");
        runner.run(context -> {
            var gate = context.getBean(BEAN, AccountGate.class);
            assertThat(gate.getEnabledAccounts())
                    .containsExactlyInAnyOrder("account-a", "account-b");
            assertThat(gate.isEnabledFor("account-a")).isTrue();
            assertThat(gate.isEnabledFor("account-c")).isFalse();
        });
    }

    @Test
    void bindsCommaSeparatedAccounts() {
        OVERRIDES.put(PREFIX + ".enabled-accounts", "account-a, account-b");
        runner.run(context -> {
            var gate = context.getBean(BEAN, AccountGate.class);
            assertThat(gate.getEnabledAccounts())
                    .containsExactlyInAnyOrder("account-a", "account-b");
            assertThat(gate.isEnabledFor("account-a")).isTrue();
            assertThat(gate.isEnabledFor("account-b")).isTrue();
            assertThat(gate.isEnabledFor("account-c")).isFalse();
        });
    }

    @Test
    void defaultsAllowEveryAccount() {
        runner.run(context -> {
            var gate = context.getBean(BEAN, AccountGate.class);
            assertThat(gate.isEnabled()).isTrue();
            assertThat(gate.getEnabledAccounts()).isEmpty();
            assertThat(gate.isEnabledFor("account-a")).isTrue();
        });
    }

    @Test
    void disabledBlocksListedAccount() {
        OVERRIDES.put(PREFIX + ".enabled", "false");
        OVERRIDES.put(PREFIX + ".enabled-accounts[0]", "account-a");
        runner.run(context -> assertThat(
                context.getBean(BEAN, AccountGate.class).isEnabledFor("account-a")).isFalse());
    }

    @Test
    void refreshAppliesWithoutRestart() {
        runner.run(context -> {
            var gate = context.getBean(BEAN, AccountGate.class);
            assertThat(gate.isEnabledFor("account-c")).isTrue();

            OVERRIDES.put(PREFIX + ".enabled-accounts[0]", "account-a");
            context.getBean(ContextRefresher.class).refresh();

            assertThat(gate.isEnabledFor("account-a")).isTrue();
            assertThat(gate.isEnabledFor("account-c")).isFalse();
        });
    }
}
