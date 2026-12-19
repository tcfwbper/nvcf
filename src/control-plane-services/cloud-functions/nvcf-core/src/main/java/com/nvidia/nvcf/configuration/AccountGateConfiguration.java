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

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.cloud.context.config.annotation.RefreshScope;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

// One AccountGate bean per gated feature. A new gated feature adds a @Bean here, bound to its own
// property prefix, and is injected by bean name. @RefreshScope applies changes without a restart.
@Configuration
public class AccountGateConfiguration {

    // Whether accounts can create function deployments.
    @Bean
    @RefreshScope
    @ConfigurationProperties(prefix = "nvcf.function-deployments")
    public AccountGate functionDeploymentGate() {
        return new AccountGate();
    }
}
