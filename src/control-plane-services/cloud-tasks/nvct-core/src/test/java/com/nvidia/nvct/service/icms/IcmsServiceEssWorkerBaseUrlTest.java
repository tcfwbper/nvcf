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
package com.nvidia.nvct.service.icms;

import static com.nvidia.nvct.util.TestConstants.TEST_NCA_ID;
import static com.nvidia.nvct.util.TestConstants.TEST_TASK_ID_1;
import static com.nvidia.nvct.util.TestConstants.TEST_TASK_NAME_1;
import static org.assertj.core.api.Assertions.assertThat;

import com.github.tomakehurst.wiremock.stubbing.ServeEvent;
import com.nvidia.boot.mock.ngc.MockCasServer;
import com.nvidia.nvct.IntegrationTestConfiguration;
import com.nvidia.nvct.NvctTestApp;
import com.nvidia.nvct.grpc.TestTaskService;
import com.nvidia.nvct.service.registry.RegistryArtifactService;
import com.nvidia.nvct.service.task.TaskService;
import com.nvidia.nvct.util.MockEssServer;
import com.nvidia.nvct.util.MockIcmsServer;
import com.nvidia.nvct.util.MockNotaryServer;
import com.nvidia.nvct.util.MockNvcfServer;
import com.nvidia.nvct.util.TestUtil;
import java.net.URL;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Base64;
import java.util.Map;
import java.util.stream.Collectors;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.context.ApplicationContextInitializer;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.core.env.StandardEnvironment;
import org.springframework.core.env.SystemEnvironmentPropertySource;
import org.springframework.test.context.ContextConfiguration;
import tools.jackson.databind.json.JsonMapper;

@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@SpringBootTest(
        classes = {NvctTestApp.class, IntegrationTestConfiguration.class},
        webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = "spring.profiles.active=test")
@ContextConfiguration(initializers = {
        IntegrationTestConfiguration.Initializer.class,
        IcmsServiceEssWorkerBaseUrlTest.WorkerEssBaseUrlEnvironment.class})
class IcmsServiceEssWorkerBaseUrlTest {

    private static final String WORKER_ESS_BASE_URL = "https://ess.example.test";

    @Autowired
    private IcmsService icmsService;

    @Autowired
    private TestTaskService testTaskService;

    @Autowired
    private JsonMapper jsonMapper;

    @Autowired
    private TaskService taskService;

    @Autowired
    private RegistryArtifactService artifactService;

    @Value("${nvct.ess.base-url}")
    private String essBaseUrl;

    @Value("${nvct.notary.base-url}")
    private String notaryBaseUrl;

    @Value("${spring.security.oauth2.client.registration.notary.client-id}")
    private String notaryClientId;

    @Value("${nvct.nvcf.base-url}")
    private URL nvcfBaseUrl;

    @Value("${nvct.icms.base-url}")
    private URL icmsBaseUrl;

    @Value("${nvct.registries.recognized.model.ngc.hostname}")
    private String casBaseUrl;

    @Value("${nvct.registries.recognized.model.ngc.oauth2.base-url}")
    private String authnBaseUrl;

    @BeforeAll
    void beforeAll() {
        MockNvcfServer.start(nvcfBaseUrl);
        MockIcmsServer.start(icmsBaseUrl, jsonMapper);
        MockCasServer.start(authnBaseUrl, casBaseUrl);
        MockEssServer.start(essBaseUrl);
        MockNotaryServer.start(notaryBaseUrl, notaryClientId);
    }

    @AfterAll
    void cleanup() {
        MockNvcfServer.stop();
        MockIcmsServer.stop();
        MockCasServer.stop();
        MockEssServer.stop();
        MockNotaryServer.stop();
    }

    @AfterEach
    void afterEach() {
        artifactService.invalidateCache();
        testTaskService.clearAll();
    }

    @Test
    void shouldAdvertiseWorkerEssBaseUrlToTaskWorker() {
        var task = TestUtil.createTaskEntity(TEST_TASK_ID_1, TEST_NCA_ID, TEST_TASK_NAME_1,
                                             jsonMapper);
        task.setHasSecrets(true);
        taskService.saveTask(task);

        var requestId = icmsService.scheduleInstance(task);

        assertThat(requestId).isNotNull();
        assertThat(essBaseUrl).isNotEqualTo(WORKER_ESS_BASE_URL);
        var envVars = launchEnvironment(
                MockIcmsServer.getMockIcmsServer().getAllServeEvents().getFirst());
        assertThat(envVars)
                .containsEntry("ESS_FQDN", WORKER_ESS_BASE_URL)
                .containsEntry("TASK_SECRETS_PRESENT", "true");
        assertThat(envVars.get("SECRETS_ASSERTION_TOKEN")).isNotBlank();
        // The control plane's own ESS calls stay on nvct.ess.base-url.
        assertThat(MockEssServer.getMockEssServer().getAllServeEvents())
                .anyMatch(event -> event.getRequest().getUrl().contains("/registry-credentials/"));

        taskService.deleteTask(task);
    }

    private static Map<String, String> launchEnvironment(ServeEvent icmsRequest) {
        var encoded = Arrays.stream(icmsRequest.getRequest().getBodyAsString().split("&"))
                .map(param -> param.split("=", 2))
                .filter(param -> decode(param[0]).equals("LaunchSpecification.Environment"))
                .map(param -> decode(param[1]))
                .findFirst()
                .orElseThrow();
        var decoded = new String(Base64.getDecoder().decode(encoded), StandardCharsets.UTF_8);
        return Arrays.stream(decoded.split("\n"))
                .map(line -> line.split("=", 2))
                .collect(Collectors.toMap(entry -> entry[0],
                                          entry -> entry.length > 1 ? entry[1] : ""));
    }

    private static String decode(String value) {
        return URLDecoder.decode(value, StandardCharsets.UTF_8);
    }

    // Supplies the value the way the stack does: as the NVCT_ESS_WORKER_BASE_URL
    // environment variable, not as a property.
    static class WorkerEssBaseUrlEnvironment
            implements ApplicationContextInitializer<ConfigurableApplicationContext> {

        @Override
        public void initialize(ConfigurableApplicationContext context) {
            context.getEnvironment().getPropertySources().addFirst(
                    new SystemEnvironmentPropertySource(
                            "test-" + StandardEnvironment.SYSTEM_ENVIRONMENT_PROPERTY_SOURCE_NAME,
                            Map.of("NVCT_ESS_WORKER_BASE_URL", WORKER_ESS_BASE_URL)));
        }
    }
}
