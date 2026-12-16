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

import static com.github.tomakehurst.wiremock.client.WireMock.aResponse;
import static com.github.tomakehurst.wiremock.client.WireMock.post;
import static com.github.tomakehurst.wiremock.client.WireMock.postRequestedFor;
import static com.github.tomakehurst.wiremock.client.WireMock.urlPathEqualTo;
import static com.nvidia.nvct.util.MockApiKeysServer.EVALUATION_URI_PATH;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.http.HttpHeaders.CONTENT_TYPE;
import static org.springframework.http.MediaType.APPLICATION_JSON_VALUE;
import static org.springframework.http.MediaType.TEXT_HTML_VALUE;

import tools.jackson.databind.json.JsonMapper;
import com.nvidia.boot.exceptions.ForbiddenException;
import com.nvidia.boot.exceptions.UpstreamException;
import com.nvidia.nvct.IntegrationTestConfiguration;
import com.nvidia.nvct.NvctTestApp;
import com.nvidia.nvct.configuration.staticclientauth.StaticClientAuthConfiguration.StaticClientApiKeysProperties;
import com.nvidia.nvct.util.MockApiKeysServer;
import java.util.Optional;
import java.util.stream.Stream;
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.ContextConfiguration;
import org.springframework.web.reactive.function.client.WebClient;

@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@Slf4j
@SpringBootTest(
        classes = {NvctTestApp.class, IntegrationTestConfiguration.class},
        webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = "spring.profiles.active=test")
@ContextConfiguration(initializers = IntegrationTestConfiguration.Initializer.class)
class ApiKeysClientTest {

    @Value("${nvct.api-keys.base-url}")
    private String apiKeysBaseUrl;

    @BeforeEach
    void setUp() {
        MockApiKeysServer.start(apiKeysBaseUrl);
    }

    @AfterEach
    void reset() {
        MockApiKeysServer.resetToDefault();
    }

    @AfterAll
    void tearDown() {
        MockApiKeysServer.stop();
    }

    @Test
    void fetchApiKeyValidationResultPostsToConfiguredEvaluationUri() {
        var client = apiKeysClient();

        client.fetchApiKeyValidationResult("my-api-key");

        MockApiKeysServer.getMockApiKeysServer()
                .verify(1, postRequestedFor(urlPathEqualTo(EVALUATION_URI_PATH)));
    }

    // Key services that predate ownerNcaId omit it; validation must still succeed.
    @Test
    void fetchApiKeyValidationResultWithoutOwnerNcaId() {
        MockApiKeysServer.getMockApiKeysServer().stubFor(
                post(urlPathEqualTo(EVALUATION_URI_PATH))
                        .willReturn(aResponse().withStatus(200)
                                            .withHeader(CONTENT_TYPE, APPLICATION_JSON_VALUE)
                                            .withBody("""
                                                    {"namespace": "nvct", "rule_name": "apikey.allow",
                                                     "result": {"allowed": true, "ncaId": "nca-1",
                                                                "ownerId": "owner-1",
                                                                "policy": {"resources": [],
                                                                           "scopes": ["list_tasks"],
                                                                           "product": "nvct"}}}
                                                    """)));

        var result = apiKeysClient().fetchApiKeyValidationResult("my-api-key");

        assertThat(result.valid()).isTrue();
        assertThat(result.ncaId()).isEqualTo("nca-1");
        assertThat(result.ownerNcaId()).isNull();
    }

    // A response without a result is a denial, so ApiKeysService evicts any cached grant.
    @Test
    void fetchApiKeyValidationResultWithoutResultIsForbidden() {
        MockApiKeysServer.getMockApiKeysServer().stubFor(
                post(urlPathEqualTo(EVALUATION_URI_PATH))
                        .willReturn(aResponse().withStatus(200)
                                            .withHeader(CONTENT_TYPE, APPLICATION_JSON_VALUE)
                                            .withBody("""
                                                    {"namespace": "nvct",
                                                     "rule_name": "apikey.allow"}
                                                    """)));

        assertThatThrownBy(() -> apiKeysClient().fetchApiKeyValidationResult("my-api-key"))
                .isInstanceOf(ForbiddenException.class);
    }

    // A JSON null is an answer without a result, so the key is denied.
    @Test
    void fetchApiKeyValidationResultWithJsonNullBodyIsForbidden() {
        stubRawResponse(APPLICATION_JSON_VALUE, "null");

        assertThatThrownBy(() -> apiKeysClient().fetchApiKeyValidationResult("my-api-key"))
                .isInstanceOf(ForbiddenException.class);
    }

    // A zero-length body is no answer, so it is an outage and ApiKeysService may use its backup.
    @Test
    void fetchApiKeyValidationResultWithEmptyBodyIsUpstreamFailure() {
        stubRawResponse(APPLICATION_JSON_VALUE, "");

        assertThatThrownBy(() -> apiKeysClient().fetchApiKeyValidationResult("my-api-key"))
                .isInstanceOf(UpstreamException.class);
    }

    // A body over the in-memory limit cannot be read, so the key is denied.
    @Test
    void fetchApiKeyValidationResultWithTooLargeBodyIsForbidden() {
        stubRawResponse(APPLICATION_JSON_VALUE, "{\"pad\":\"" + "x".repeat(300_000) + "\"}");

        assertThatThrownBy(() -> apiKeysClient().fetchApiKeyValidationResult("my-api-key"))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(ApiKeysClient.MESG_UNREADABLE_RESULT);
    }

    private static void stubRawResponse(String contentType, String body) {
        MockApiKeysServer.getMockApiKeysServer().stubFor(
                post(urlPathEqualTo(EVALUATION_URI_PATH))
                        .willReturn(aResponse().withStatus(200)
                                            .withHeader(CONTENT_TYPE, contentType)
                                            .withBody(body)));
    }

    Stream<Arguments> unreadableResults() {
        return Stream.of(
                Arguments.of("invalid JSON", APPLICATION_JSON_VALUE, "not json"),
                Arguments.of("result of the wrong shape", APPLICATION_JSON_VALUE, """
                        {"namespace":"nvct","rule_name":"apikey.allow","result":{"allowed":"maybe"}}
                        """),
                Arguments.of("not JSON", TEXT_HTML_VALUE, "<html><body>hello</body></html>"));
    }

    // API Keys answered, but the result cannot be read. That is a denial, not an outage, so
    // ApiKeysService drops any cached grant for the key.
    @ParameterizedTest(name = "{0}")
    @MethodSource("unreadableResults")
    void fetchApiKeyValidationResultWithUnreadableResultIsForbidden(
            String name, String contentType, String body) {
        stubRawResponse(contentType, body);

        assertThatThrownBy(() -> apiKeysClient().fetchApiKeyValidationResult("my-api-key"))
                .isInstanceOf(ForbiddenException.class)
                .hasMessageContaining(ApiKeysClient.MESG_UNREADABLE_RESULT);
    }

    private static ApiKeysClient apiKeysClient() {
        var baseUrl = MockApiKeysServer.getMockApiKeysServer().baseUrl();
        var staticProps = new StaticClientApiKeysProperties();
        staticProps.setToken("static-token");
        return new ApiKeysClient(
                baseUrl,
                EVALUATION_URI_PATH,
                "apiKey",
                "unused-client",
                "unused-secret",
                "",
                "http://localhost:1/unused-token",
                Optional.of(staticProps),
                WebClient.builder(),
                JsonMapper.builder().build());
    }
}
