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
package com.nvidia.nvct.service.apikeys;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.boot.exceptions.UpstreamException;
import com.nvidia.nvct.service.apikeys.ApiKeyValidationResult.Policy;
import java.io.IOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.security.oauth2.core.OAuth2AuthorizationException;
import org.springframework.security.oauth2.core.OAuth2Error;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import org.springframework.web.reactive.function.client.WebClientResponseException;

class ApiKeysServiceTest {

    private static final String API_KEY = "nvapi-key";
    private static final ApiKeyValidationResult VALID_RESULT = new ApiKeyValidationResult(
            true, "nca-id", "nca-id", "owner-id",
            new Policy(List.of(), List.of("delete_task"), "nvct"));

    private final ApiKeysClient apiKeysClient = mock(ApiKeysClient.class);
    private final ApiKeysService apiKeysService = new ApiKeysService(
            apiKeysClient, ApiKeysService.DEFAULT_OUTAGE_FALLBACK_TTL, System::nanoTime);

    @Test
    void servesTheLastGrantWhileApiKeysIsUnreachable() {
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(new UpstreamException("unavailable"));

        apiKeysService.resolveNCAIdFromApiKey(API_KEY);
        apiKeysService.invalidatePrimaryCache();

        assertThat(apiKeysService.resolveNCAIdFromApiKey(API_KEY)).isEqualTo(VALID_RESULT);
    }

    @Test
    void servesTheLastGrantWhenApiKeysCannotBeReached() {
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(new WebClientRequestException(
                        new IOException("connection refused"), HttpMethod.POST,
                        URI.create("http://api-keys"), new HttpHeaders()));

        apiKeysService.resolveNCAIdFromApiKey(API_KEY);
        apiKeysService.invalidatePrimaryCache();

        assertThat(apiKeysService.resolveNCAIdFromApiKey(API_KEY)).isEqualTo(VALID_RESULT);
    }

    @Test
    void doesNotServeAKeyRejectedWithA4xxFromBackupDuringALaterOutage() {
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(WebClientResponseException.create(
                        404, "Not Found", new HttpHeaders(), new byte[0], StandardCharsets.UTF_8))
                .thenThrow(new UpstreamException("unavailable"));

        apiKeysService.resolveNCAIdFromApiKey(API_KEY);
        apiKeysService.invalidatePrimaryCache();
        assertThatThrownBy(() -> apiKeysService.resolveNCAIdFromApiKey(API_KEY))
                .isInstanceOf(WebClientResponseException.class);
        apiKeysService.invalidatePrimaryCache();

        assertThatThrownBy(() -> apiKeysService.resolveNCAIdFromApiKey(API_KEY))
                .isInstanceOf(UpstreamException.class);
    }

    @Test
    void doesNotServeARejectedKeyFromBackupDuringALaterOutage() {
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(new ForbiddenException("Authorization failed"))
                .thenThrow(new UpstreamException("unavailable"));

        apiKeysService.resolveNCAIdFromApiKey(API_KEY);
        apiKeysService.invalidatePrimaryCache();
        assertThatThrownBy(() -> apiKeysService.resolveNCAIdFromApiKey(API_KEY))
                .isInstanceOf(ForbiddenException.class);
        apiKeysService.invalidatePrimaryCache();

        assertThatThrownBy(() -> apiKeysService.resolveNCAIdFromApiKey(API_KEY))
                .isInstanceOf(UpstreamException.class);
    }

    // 401 and 403 reject NVCT's own credentials, and 408 and 429 are transient.
    @ParameterizedTest
    @ValueSource(ints = {401, 403, 408, 429})
    void keepsTheLastGrantAfterA4xxThatIsNotAboutTheKey(int status) {
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(WebClientResponseException.create(
                        status, "", new HttpHeaders(), new byte[0], StandardCharsets.UTF_8))
                .thenThrow(new UpstreamException("unavailable"));

        apiKeysService.resolveNCAIdFromApiKey(API_KEY);
        apiKeysService.invalidatePrimaryCache();
        assertThatThrownBy(() -> apiKeysService.resolveNCAIdFromApiKey(API_KEY))
                .isInstanceOf(WebClientResponseException.class);
        apiKeysService.invalidatePrimaryCache();

        assertThat(apiKeysService.resolveNCAIdFromApiKey(API_KEY)).isEqualTo(VALID_RESULT);
    }

    @Test
    void keepsTheLastGrantAfterAnOAuthTokenFailure() {
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(new OAuth2AuthorizationException(new OAuth2Error("server_error")))
                .thenThrow(new UpstreamException("unavailable"));

        apiKeysService.resolveNCAIdFromApiKey(API_KEY);
        apiKeysService.invalidatePrimaryCache();
        assertThatThrownBy(() -> apiKeysService.resolveNCAIdFromApiKey(API_KEY))
                .isInstanceOf(OAuth2AuthorizationException.class);
        apiKeysService.invalidatePrimaryCache();

        assertThat(apiKeysService.resolveNCAIdFromApiKey(API_KEY)).isEqualTo(VALID_RESULT);
    }

    @Test
    void stopsServingTheLastGrantOnceTheConfiguredFallbackTtlPasses() {
        var nanos = new AtomicLong();
        var service = new ApiKeysService(apiKeysClient, Duration.ofMinutes(10), nanos::get);
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(new UpstreamException("unavailable"));

        service.resolveNCAIdFromApiKey(API_KEY);
        nanos.addAndGet(Duration.ofMinutes(11).toNanos());

        assertThatThrownBy(() -> service.resolveNCAIdFromApiKey(API_KEY))
                .isInstanceOf(UpstreamException.class);
    }

    @Test
    void defaultFallbackTtlKeepsServingTheLastGrantForAnHour() {
        var nanos = new AtomicLong();
        var service = new ApiKeysService(
                apiKeysClient, ApiKeysService.DEFAULT_OUTAGE_FALLBACK_TTL, nanos::get);
        when(apiKeysClient.fetchApiKeyValidationResult(API_KEY))
                .thenReturn(VALID_RESULT)
                .thenThrow(new UpstreamException("unavailable"));

        service.resolveNCAIdFromApiKey(API_KEY);
        nanos.addAndGet(Duration.ofMinutes(59).toNanos());

        assertThat(service.resolveNCAIdFromApiKey(API_KEY)).isEqualTo(VALID_RESULT);
    }
}
