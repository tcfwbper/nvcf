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

import static com.nvidia.nvcf.util.MockApiKeysServer.setApiKeyValidationResponse;
import static com.nvidia.nvcf.util.MockApiKeysServer.setRawApiKeyValidationResponse;
import static com.nvidia.nvcf.util.TestConstants.TEST_FUNCTION_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_NCA_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_OWNER_ID;
import static com.nvidia.nvcf.util.TestConstants.TEST_VERSION_ID_1;
import static org.assertj.core.api.Assertions.assertThat;

import com.nvidia.nvcf.IntegrationTestConfiguration;
import com.nvidia.nvcf.NvcfTestApp;
import com.nvidia.nvcf.service.common.TestCommonService;
import com.nvidia.nvcf.util.MockApiKeysServer;
import java.util.List;
import java.util.stream.Stream;
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.api.TestInstance.Lifecycle;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.resttestclient.TestRestTemplate;
import org.springframework.boot.resttestclient.autoconfigure.AutoConfigureTestRestTemplate;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.RequestEntity;
import org.springframework.test.context.ContextConfiguration;

// HTTP status a caller gets for each kind of API Keys answer, through the real security chain.
@TestInstance(Lifecycle.PER_CLASS)
@Slf4j
@AutoConfigureTestRestTemplate
@SpringBootTest(
        classes = {NvcfTestApp.class, IntegrationTestConfiguration.class},
        webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = "spring.profiles.active=test")
@ContextConfiguration(initializers = IntegrationTestConfiguration.Initializer.class)
class ApiKeysAuthenticationIntegrationTest {

    @Autowired
    private TestRestTemplate testRestTemplate;

    @Autowired
    private TestCommonService testCommonService;

    @Value("${nvcf.api-keys.base-url}")
    private String apiKeysBaseUrl;

    @BeforeAll
    void beforeAll() {
        MockApiKeysServer.start(apiKeysBaseUrl);
    }

    @AfterAll
    void afterAll() {
        MockApiKeysServer.stop();
    }

    @AfterEach
    void reset() {
        testCommonService.reset();
        MockApiKeysServer.resetToDefault();
    }

    Stream<Arguments> answers() {
        return Stream.of(
                Arguments.of("allowed-false", (Runnable) () -> setApiKeyValidationResponse(
                        TEST_NCA_ID, TEST_OWNER_ID, List.of(), List.of(), false)),
                Arguments.of("json-null", (Runnable) () -> setRawApiKeyValidationResponse(
                        MediaType.APPLICATION_JSON_VALUE, "null")),
                Arguments.of("invalid-json", (Runnable) () -> setRawApiKeyValidationResponse(
                        MediaType.APPLICATION_JSON_VALUE, "not json")),
                Arguments.of("wrong-shape", (Runnable) () -> setRawApiKeyValidationResponse(
                        MediaType.APPLICATION_JSON_VALUE,
                        """
                        {"namespace":"nvcf","rule_name":"apikey.allow",\
                        "result":{"allowed":"maybe"}}""")),
                Arguments.of("not-json", (Runnable) () -> setRawApiKeyValidationResponse(
                        MediaType.TEXT_HTML_VALUE, "<html><body>hello</body></html>")));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("answers")
    void deniesTheKey(String name, Runnable stub) {
        stub.run();
        var url = "/v2/nvcf/accounts/%s/queues/functions/%s/versions/%s"
                .formatted(TEST_NCA_ID, TEST_FUNCTION_ID, TEST_VERSION_ID_1);
        var request = RequestEntity.get(url)
                .header("Authorization", "Bearer nvapi-stg-" + name)
                .build();

        var response = testRestTemplate.exchange(request, String.class);

        log.info("API Keys answer '{}': status {}, body {}", name, response.getStatusCode(),
                 response.getBody());
        assertThat(response.getStatusCode()).isEqualTo(HttpStatus.FORBIDDEN);
    }
}
