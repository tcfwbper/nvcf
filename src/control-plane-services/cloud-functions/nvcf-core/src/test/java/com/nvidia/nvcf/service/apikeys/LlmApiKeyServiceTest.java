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
package com.nvidia.nvcf.service.apikeys;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.boot.exceptions.UpstreamException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.http.HttpHeaders;
import org.springframework.security.oauth2.core.OAuth2AuthorizationException;
import org.springframework.security.oauth2.core.OAuth2Error;
import org.springframework.web.reactive.function.client.WebClientResponseException;

@ExtendWith(MockitoExtension.class)
class LlmApiKeyServiceTest {

    @Mock
    private ApiKeysClient apiKeysClient;

    private static ApiKeyValidationResult result(String ncaId) {
        return new ApiKeyValidationResult(
                true,
                ncaId,
                ncaId,
                "owner-" + ncaId,
                new ApiKeyValidationResult.Policy(List.of(), List.of("invoke_function"), "product"),
                new ApiKeyValidationResult.RateLimitAttributes("1000-M", "500-M"));
    }

    private LlmApiKeyService service() {
        return new LlmApiKeyService(
                apiKeysClient, ApiKeysService.DEFAULT_OUTAGE_FALLBACK_TTL, System::nanoTime);
    }

    @Test
    void resolveForLlmInvocation_cachesRepeatedRequestsForSameKey() {
        var result = result("nca-1");
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1")).thenReturn(result);
        var llmApiKeyService = service();

        var first = llmApiKeyService.resolveForLlmInvocation("key-1");
        var second = llmApiKeyService.resolveForLlmInvocation("key-1");

        assertThat(first).isEqualTo(result);
        assertThat(second).isEqualTo(result);
        verify(apiKeysClient, times(1)).fetchLlmApiKeyValidationResult("key-1");
    }

    @Test
    void resolveForLlmInvocation_loadsDistinctKeysIndependently() {
        var resultForKey1 = result("nca-1");
        var resultForKey2 = result("nca-2");
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1")).thenReturn(resultForKey1);
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-2")).thenReturn(resultForKey2);
        var llmApiKeyService = service();

        assertThat(llmApiKeyService.resolveForLlmInvocation("key-1")).isEqualTo(resultForKey1);
        assertThat(llmApiKeyService.resolveForLlmInvocation("key-2")).isEqualTo(resultForKey2);
        // repeat key-1 to prove it's still independently cached, not clobbered by key-2's load
        assertThat(llmApiKeyService.resolveForLlmInvocation("key-1")).isEqualTo(resultForKey1);

        verify(apiKeysClient, times(1)).fetchLlmApiKeyValidationResult("key-1");
        verify(apiKeysClient, times(1)).fetchLlmApiKeyValidationResult("key-2");
    }

    @Test
    void resolveForLlmInvocation_fallsBackToBackupCacheWhenUpstreamUnreachable() {
        var result = result("nca-1");
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1"))
                .thenReturn(result)
                .thenThrow(new UpstreamException("NAK unreachable"));
        var llmApiKeyService = service();

        // populates both the primary and the backup cache
        assertThat(llmApiKeyService.resolveForLlmInvocation("key-1")).isEqualTo(result);

        // force a reload without touching the backup cache
        llmApiKeyService.invalidatePrimaryCache();

        assertThat(llmApiKeyService.resolveForLlmInvocation("key-1")).isEqualTo(result);
        verify(apiKeysClient, times(2)).fetchLlmApiKeyValidationResult("key-1");
    }

    @Test
    void resolveForLlmInvocation_throwsWhenUnreachableAndNotInBackupCache() {
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1"))
                .thenThrow(new UpstreamException("NAK unreachable"));
        var llmApiKeyService = service();

        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(UpstreamException.class);
    }

    @Test
    void resolveForLlmInvocation_doesNotServeARejectedKeyFromBackupDuringALaterOutage() {
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1"))
                .thenReturn(result("nca-1"))
                .thenThrow(new ForbiddenException("Authorization failed"))
                .thenThrow(new UpstreamException("NAK unreachable"));
        var llmApiKeyService = service();

        llmApiKeyService.resolveForLlmInvocation("key-1");
        llmApiKeyService.invalidatePrimaryCache();
        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(ForbiddenException.class);
        llmApiKeyService.invalidatePrimaryCache();

        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(UpstreamException.class);
    }

    @Test
    void resolveForLlmInvocation_doesNotServeAKeyRejectedWithA4xxFromBackupDuringALaterOutage() {
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1"))
                .thenReturn(result("nca-1"))
                .thenThrow(WebClientResponseException.create(
                        404, "Not Found", new HttpHeaders(), new byte[0], StandardCharsets.UTF_8))
                .thenThrow(new UpstreamException("NAK unreachable"));
        var llmApiKeyService = service();

        llmApiKeyService.resolveForLlmInvocation("key-1");
        llmApiKeyService.invalidatePrimaryCache();
        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(WebClientResponseException.class);
        llmApiKeyService.invalidatePrimaryCache();

        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(UpstreamException.class);
    }

    // 401 and 403 reject NVCF's own credentials, and 408 and 429 are transient.
    @ParameterizedTest
    @ValueSource(ints = {401, 403, 408, 429})
    void resolveForLlmInvocation_keepsTheLastGrantAfterA4xxThatIsNotAboutTheKey(int status) {
        var result = result("nca-1");
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1"))
                .thenReturn(result)
                .thenThrow(WebClientResponseException.create(
                        status, "", new HttpHeaders(), new byte[0], StandardCharsets.UTF_8))
                .thenThrow(new UpstreamException("NAK unreachable"));
        var llmApiKeyService = service();

        llmApiKeyService.resolveForLlmInvocation("key-1");
        llmApiKeyService.invalidatePrimaryCache();
        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(WebClientResponseException.class);
        llmApiKeyService.invalidatePrimaryCache();

        assertThat(llmApiKeyService.resolveForLlmInvocation("key-1")).isEqualTo(result);
    }

    @Test
    void resolveForLlmInvocation_keepsTheLastGrantAfterAnOAuthTokenFailure() {
        var result = result("nca-1");
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1"))
                .thenReturn(result)
                .thenThrow(new OAuth2AuthorizationException(new OAuth2Error("server_error")))
                .thenThrow(new UpstreamException("NAK unreachable"));
        var llmApiKeyService = service();

        llmApiKeyService.resolveForLlmInvocation("key-1");
        llmApiKeyService.invalidatePrimaryCache();
        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(OAuth2AuthorizationException.class);
        llmApiKeyService.invalidatePrimaryCache();

        assertThat(llmApiKeyService.resolveForLlmInvocation("key-1")).isEqualTo(result);
    }

    @Test
    void resolveForLlmInvocation_stopsServingTheLastGrantOnceTheConfiguredFallbackTtlPasses() {
        var nanos = new AtomicLong();
        var llmApiKeyService = new LlmApiKeyService(
                apiKeysClient, Duration.ofMinutes(10), nanos::get);
        when(apiKeysClient.fetchLlmApiKeyValidationResult("key-1"))
                .thenReturn(result("nca-1"))
                .thenThrow(new UpstreamException("NAK unreachable"));

        llmApiKeyService.resolveForLlmInvocation("key-1");
        nanos.addAndGet(Duration.ofMinutes(11).toNanos());

        assertThatThrownBy(() -> llmApiKeyService.resolveForLlmInvocation("key-1"))
                .isInstanceOf(UpstreamException.class);
    }
}
