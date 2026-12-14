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
package com.nvidia.nvcf.configuration.notary;

import static org.assertj.core.api.Assertions.assertThat;

import com.nvidia.nvcf.configuration.notary.NotaryConfiguration.NotaryConfigurationProperties;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.security.oauth2.jwt.Jwt;
import org.springframework.test.util.ReflectionTestUtils;

class NotaryTokenAudienceTest {

    private static final String ISSUER = "http://notary.example";
    private static final String NVCF_AUDIENCE = "nvcf-api";

    @Test
    void acceptsTheConfiguredAudienceInAnyPosition() {
        assertThat(validate(List.of("other-service", NVCF_AUDIENCE)).hasErrors()).isFalse();
    }

    @Test
    void rejectsTokensWithoutTheConfiguredAudience() {
        assertThat(validate(List.of("other-service")).hasErrors()).isTrue();
    }

    @Test
    void rejectsTokensWithoutAnyAudience() {
        assertThat(validate(null).hasErrors()).isTrue();
    }

    private static org.springframework.security.oauth2.core.OAuth2TokenValidatorResult validate(
            List<String> audiences) {
        var properties = new NotaryConfigurationProperties();
        properties.setIssuerUri(ISSUER);
        var configuration = new NotaryAuthManagerConfiguration(properties);
        ReflectionTestUtils.setField(configuration, "nvcfAudience", NVCF_AUDIENCE);
        var builder = Jwt.withTokenValue("token")
                .header("alg", "none")
                .issuer(ISSUER)
                .issuedAt(Instant.now())
                .claim("assertion", Map.of("ncaId", "nca", "clientId", "client"));
        if (audiences != null) {
            builder.audience(audiences);
        }
        return configuration.notaryTokenValidator().validate(builder.build());
    }
}
