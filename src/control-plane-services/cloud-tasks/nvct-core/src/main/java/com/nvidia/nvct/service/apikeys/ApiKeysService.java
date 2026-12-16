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

import static com.nvidia.nvct.service.apikeys.ApiKeyValidationResult.POLICY_RESULT_ATTRIBUTE;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.github.benmanes.caffeine.cache.LoadingCache;
import com.github.benmanes.caffeine.cache.Scheduler;
import com.github.benmanes.caffeine.cache.Ticker;
import com.google.common.annotations.VisibleForTesting;
import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.boot.exceptions.UpstreamException;
import com.nvidia.nvct.service.apikeys.ApiKeyValidationResult.ApiKeyTaskAccess;
import java.time.Duration;
import java.util.Optional;
import java.util.Set;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.security.core.Authentication;
import org.springframework.security.oauth2.core.OAuth2AuthenticatedPrincipal;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import org.springframework.web.reactive.function.client.WebClientResponseException;

@Slf4j
@Service
public class ApiKeysService {
    static final Duration DEFAULT_OUTAGE_FALLBACK_TTL = Duration.ofMinutes(60);

    // 4xx statuses from API Keys that are not about the API key in the request: 401 and 403 mean
    // API Keys rejected our own access token, and 408 and 429 mean it wants us to try again later.
    private static final Set<Integer> API_KEYS_STATUSES_NOT_ABOUT_THE_KEY =
            Set.of(401, 403, 408, 429);

    private static final String MESG_POLICY_RESULT_FROM_BACKUP_CACHE =
            "Returning ApiKeyValidationResult from backup cache as ApiKeys is not reachable - '{}'";
    private static final String MESG_POLICY_RESULT_NOT_IN_BACKUP_CACHE =
            "ApiKeys is not reachable and ApiKeyValidationResult is not in backup cache - '{}'";
    private static final String MESG_API_KEY_VALIDATION_RESULT =
            "Api Key Validation Result: '{}'";

    private final ApiKeysClient apiKeysClient;
    private final LoadingCache<String, ApiKeyValidationResult> apiKeysCache;
    private final Cache<String, ApiKeyValidationResult> apiKeysBackupCache;

    // outageFallbackTtl is how long a successful validation may be reused while API Keys is
    // unreachable, counted from that validation. A result served this way is then kept in the
    // one-minute primary cache, so the effective limit is this value plus one minute.
    @Autowired
    public ApiKeysService(
            ApiKeysClient apiKeysClient,
            @Value("${nvct.api-keys.outage-fallback-cache.ttl:60m}")
            Duration outageFallbackTtl) {
        this(apiKeysClient, outageFallbackTtl, Ticker.systemTicker());
    }

    @VisibleForTesting
    ApiKeysService(ApiKeysClient apiKeysClient, Duration outageFallbackTtl, Ticker ticker) {
        this.apiKeysClient = apiKeysClient;
        this.apiKeysCache = Caffeine.newBuilder()
                .maximumSize(512).expireAfterWrite(Duration.ofMinutes(1))
                .ticker(ticker)
                .scheduler(Scheduler.systemScheduler())
                .build(this::fetchApiKeyValidationResult);
        this.apiKeysBackupCache = Caffeine.newBuilder()
                .maximumSize(512).expireAfterWrite(outageFallbackTtl)
                .ticker(ticker)
                .scheduler(Scheduler.systemScheduler())
                .build();
    }

    private ApiKeyValidationResult fetchApiKeyValidationResult(String apiKey) {
        try {
            var result = apiKeysClient.fetchApiKeyValidationResult(apiKey);
            log.debug(MESG_API_KEY_VALIDATION_RESULT, result);
            apiKeysBackupCache.put(apiKey, result);
            return result;
        } catch (WebClientRequestException | UpstreamException ex) {
            // Use the backup cache only when Api Keys did not answer: WebClientRequestException
            // when the request to Api Keys, or to the OAuth token endpoint used to call it, fails
            // before a response arrives, and UpstreamException for a 5xx or an empty response
            // after retries. Other exceptions do not use the backup cache.
            return fetchApiKeyValidationResultFromBackupCache(apiKey, ex);
        } catch (ForbiddenException | WebClientResponseException ex) {
            if (deniesKey(ex)) {
                apiKeysBackupCache.invalidate(apiKey);
            }
            throw ex;
        }
    }

    public ApiKeyValidationResult resolveNCAIdFromApiKey(String apiKey) {
        return apiKeysCache.get(apiKey);
    }

    // Returns true when API Keys has rejected the API key, so its cached grant must be dropped. It
    // rejects a key with valid=false, a result we cannot read, or a 4xx status not in
    // API_KEYS_STATUSES_NOT_ABOUT_THE_KEY.
    static boolean deniesKey(RuntimeException ex) {
        if (ex instanceof WebClientResponseException response) {
            var status = response.getStatusCode();
            return status.is4xxClientError()
                    && !API_KEYS_STATUSES_NOT_ABOUT_THE_KEY.contains(status.value());
        }
        return ex instanceof ForbiddenException;
    }

    @VisibleForTesting
    public void invalidateCache() {
        apiKeysCache.invalidateAll();
        apiKeysBackupCache.invalidateAll();
    }

    @VisibleForTesting
    public void invalidatePrimaryCache() {
        apiKeysCache.invalidateAll();
    }

    public static Optional<ApiKeyTaskAccess> isApiKeyAuth(Authentication authentication) {
        if (!(authentication.getPrincipal() instanceof OAuth2AuthenticatedPrincipal principal)) {
            return Optional.empty();
        }
        if (principal.getAttribute(
                ApiKeyValidationResult.TASK_ACCESS_ATTRIBUTE) instanceof ApiKeyTaskAccess access) {
            return Optional.of(access);
        }
        return Optional.empty();
    }

    public Optional<ApiKeyValidationResult> getApiKeyValidationResult(
            Authentication authentication) {
        if (!(authentication.getPrincipal() instanceof OAuth2AuthenticatedPrincipal principal)) {
            return Optional.empty();
        }
        if (principal.getAttribute(
                POLICY_RESULT_ATTRIBUTE) instanceof ApiKeyValidationResult policyResult) {
            return Optional.of(policyResult);
        }
        return Optional.empty();
    }

    private ApiKeyValidationResult fetchApiKeyValidationResultFromBackupCache(
            String apiKey,
            RuntimeException ex) {
        var policyResult = apiKeysBackupCache.getIfPresent(apiKey);
        if (policyResult == null) {
            log.error(MESG_POLICY_RESULT_NOT_IN_BACKUP_CACHE, ex.getMessage());
            throw ex;
        }
        log.info(MESG_POLICY_RESULT_FROM_BACKUP_CACHE, ex.getMessage());
        return policyResult;
    }
}
