package com.example.elo_rating_app.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientResponseException;
import reactor.core.publisher.Mono;

import jakarta.annotation.PostConstruct;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Base64;
import java.util.HashMap;
import java.util.Map;
import java.util.List;
import java.util.ArrayList;

@Service
public class QwenVLApiService {
    private static final Logger logger = LoggerFactory.getLogger(QwenVLApiService.class);

    @Value("${qwen.api.key:}")
    private String qwenApiKey;

    @Value("${qwen.api.base-url:https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions}")
    private String qwenBaseUrl;

    @Value("${qwen.api.model:qwen-vl-plus}")
    private String qwenModel;

    @Value("${app.upload.dir:elo-uploads}")
    private String uploadDir;

    private final ObjectMapper objectMapper;
    private WebClient webClientInstance;

    public QwenVLApiService() {
        this.objectMapper = new ObjectMapper();
    }

    @PostConstruct
    public void init() {
        // 验证API密钥是否已配置
        if (qwenApiKey == null || qwenApiKey.trim().isEmpty() ||
                "YOUR_QWEN_API_KEY_HERE".equals(qwenApiKey) ||
                "YOUR_ACTUAL_QWEN_API_KEY".equals(qwenApiKey)) {
            logger.error("Qwen API密钥未正确配置！请在application.properties中设置qwen.api.key");
            throw new IllegalStateException("Qwen API密钥未正确配置");
        }

        logger.info("初始化Qwen API客户端...");
        logger.info("API Base URL: {}", qwenBaseUrl);
        logger.info("API Model: {}", qwenModel);
        logger.info("Upload Dir: {}", uploadDir);

        try {
            this.webClientInstance = WebClient.builder()
                    .baseUrl(qwenBaseUrl)
                    .defaultHeader(HttpHeaders.CONTENT_TYPE, MediaType.APPLICATION_JSON_VALUE)
                    .defaultHeader(HttpHeaders.AUTHORIZATION, "Bearer " + qwenApiKey)
                    .defaultHeader("X-DashScope-Async", "enable")
                    .codecs(configurer -> configurer.defaultCodecs().maxInMemorySize(10 * 1024 * 1024)) // 10MB
                    .build();

            logger.info("Qwen API客户端初始化成功");

            // 启动时验证API连接
            validateApiConnection().subscribe(
                    isValid -> {
                        if (isValid) {
                            logger.info("[系统启动] AI评估系统已就绪，等待指令...");
                        } else {
                            logger.error("[系统启动] AI服务连接异常");
                        }
                    },
                    error -> logger.error("[系统启动] AI服务连接验证失败", error)
            );

        } catch (Exception e) {
            logger.error("初始化Qwen API客户端失败", e);
            throw new IllegalStateException("无法初始化Qwen API客户端", e);
        }
    }
    
    /**
     * 调用Qwen-VL-Plus API进行图像对比分析
     */
    public Mono<QwenVLResponse> analyzeImageComparison(String image1Filename, String image2Filename, 
                                                       String prompt, Map<String, Object> contextData) {
        try {
            // 读取图像文件并转换为base64
            String image1Base64 = encodeImageToBase64(image1Filename);
            String image2Base64 = encodeImageToBase64(image2Filename);
            
            // 构建请求体
            Map<String, Object> requestBody = buildRequestBody(image1Base64, image2Base64, prompt, contextData);
            
            // 发送请求
            logger.info("正在调用Qwen-VL-Plus API进行图像对比分析...");
            return webClientInstance.post()
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(requestBody)
                .retrieve()
                .bodyToMono(String.class)
                .map(this::parseQwenVLResponse)
                .onErrorResume(throwable -> {
                    logger.error("Qwen-VL-Plus API调用失败", throwable);
                    String errorMsg = "API调用失败";
                    if (throwable instanceof WebClientResponseException) {
                        WebClientResponseException webEx = (WebClientResponseException) throwable;
                        errorMsg += " (HTTP " + webEx.getStatusCode() + "): " + webEx.getResponseBodyAsString();
                    } else {
                        errorMsg += ": " + throwable.getMessage();
                    }
                    return Mono.just(new QwenVLResponse(false, errorMsg, 0.0));
                });
                
        } catch (IOException e) {
            return Mono.just(new QwenVLResponse(false, "图像文件读取失败: " + e.getMessage(), 0.0));
        }
    }
    
    /**
     * 编码图像文件为Base64
     */
    private String encodeImageToBase64(String filename) throws IOException {
        Path imagePath = Paths.get(uploadDir, filename);
        byte[] imageBytes = Files.readAllBytes(imagePath);
        return Base64.getEncoder().encodeToString(imageBytes);
    }
    
    /**
     * 构建Qwen-VL-Plus API请求体
     */
    private Map<String, Object> buildRequestBody(String image1Base64, String image2Base64, 
                                                 String prompt, Map<String, Object> contextData) {
        Map<String, Object> requestBody = new HashMap<>();
        
        // 设置模型
        requestBody.put("model", qwenModel);
        
        // 构建输入内容
        Map<String, Object> input = new HashMap<>();
        
        // 构建消息数组
        List<Map<String, Object>> messages = new ArrayList<>();
        Map<String, Object> message = new HashMap<>();
        message.put("role", "user");
        
        // 构建内容数组
        List<Map<String, Object>> content = new ArrayList<>();
        
        // 添加文本提示
        content.add(Map.of("text", buildEnhancedPrompt(prompt)));
        
        // 添加第一张图片
        content.add(Map.of("image", "data:image/jpeg;base64," + image1Base64));
        
        // 添加场景分隔说明
        content.add(Map.of("text", "以上是场景A"));
        
        // 添加第二张图片
        content.add(Map.of("image", "data:image/jpeg;base64," + image2Base64));
        
        // 添加最终指导
        content.add(Map.of("text", "以上是场景B。请基于这两个场景进行详细对比分析，并严格按照JSON格式返回结果。"));
        
        message.put("content", content);
        messages.add(message);
        input.put("messages", messages);
        
        requestBody.put("input", input);
        
        // 添加参数配置
        Map<String, Object> parameters = new HashMap<>();
        parameters.put("result_format", "message");
        parameters.put("max_tokens", 2048);
        parameters.put("temperature", 0.7);
        parameters.put("top_p", 0.9);
        parameters.put("top_k", 50);
        parameters.put("repetition_penalty", 1.1);
        
        requestBody.put("parameters", parameters);
        
        return requestBody;
    }
    
    /**
     * 构建增强的提示词
     */
    private String buildEnhancedPrompt(String originalPrompt) {
        StringBuilder enhancedPrompt = new StringBuilder();
        enhancedPrompt.append(originalPrompt);
        enhancedPrompt.append("\n\n请严格按照以下JSON格式返回分析结果：\n");
        enhancedPrompt.append("{\n");
        enhancedPrompt.append("  \"winner\": \"A或B\",\n");
        enhancedPrompt.append("  \"confidence\": 85,\n");
        enhancedPrompt.append("  \"reasoning\": \"详细的评估理由和分析\",\n");
        enhancedPrompt.append("  \"sceneA_analysis\": \"场景A的特征分析\",\n");
        enhancedPrompt.append("  \"sceneB_analysis\": \"场景B的特征分析\",\n");
        enhancedPrompt.append("  \"key_differences\": [\"差异点1\", \"差异点2\", \"差异点3\"],\n");
        enhancedPrompt.append("  \"sceneA_score\": 4.0,\n");
        enhancedPrompt.append("  \"sceneB_score\": 3.5,\n");
        enhancedPrompt.append("  \"dimension_analysis\": \"针对当前评估维度的专业分析\"\n");
        enhancedPrompt.append("}\n\n");
        enhancedPrompt.append("注意：\n");
        enhancedPrompt.append("- winner必须是\"A\"或\"B\"\n");
        enhancedPrompt.append("- confidence是0-100的数值\n");
        enhancedPrompt.append("- sceneA_score和sceneB_score是1.0-5.0的评分\n");
        enhancedPrompt.append("- 请提供详细且有洞察力的分析\n");
        
        return enhancedPrompt.toString();
    }
    
    /**
     * 解析Qwen-VL-Plus API响应
     */
    private QwenVLResponse parseQwenVLResponse(String jsonResponse) {
        try {
            JsonNode rootNode = objectMapper.readTree(jsonResponse);
            
            // 检查是否有错误
            if (rootNode.has("code") && !rootNode.get("code").asText().equals("200")) {
                String errorMessage = rootNode.has("message") ? 
                    rootNode.get("message").asText() : "未知API错误";
                return new QwenVLResponse(false, "API错误: " + errorMessage, 0.0);
            }
            
            // 获取输出内容
            JsonNode outputNode = rootNode.get("output");
            if (outputNode == null) {
                return new QwenVLResponse(false, "未获取到有效响应", 0.0);
            }
            
            JsonNode choicesNode = outputNode.get("choices");
            if (choicesNode == null || choicesNode.size() == 0) {
                return new QwenVLResponse(false, "响应选择为空", 0.0);
            }
            
            JsonNode firstChoice = choicesNode.get(0);
            JsonNode messageNode = firstChoice.get("message");
            if (messageNode == null) {
                return new QwenVLResponse(false, "响应消息为空", 0.0);
            }
            
            String responseText = messageNode.get("content").asText();
            
            // 获取使用信息计算置信度
            JsonNode usageNode = rootNode.get("usage");
            double confidenceScore = calculateConfidenceScore(usageNode, responseText);
            
            // 尝试解析JSON结构化响应
            try {
                // 提取JSON内容（可能被包装在其他文本中）
                String jsonContent = extractJsonContent(responseText);
                JsonNode parsedResponse = objectMapper.readTree(jsonContent);
                
                String winner = parsedResponse.has("winner") ? parsedResponse.get("winner").asText() : null;
                double confidence = parsedResponse.has("confidence") ? parsedResponse.get("confidence").asDouble() : 0.0;
                String reasoning = parsedResponse.has("reasoning") ? parsedResponse.get("reasoning").asText() : null;
                String sceneAAnalysis = parsedResponse.has("sceneA_analysis") ? parsedResponse.get("sceneA_analysis").asText() : null;
                String sceneBAnalysis = parsedResponse.has("sceneB_analysis") ? parsedResponse.get("sceneB_analysis").asText() : null;
                
                List<String> keyDifferences = new ArrayList<>();
                if (parsedResponse.has("key_differences")) {
                    JsonNode differencesNode = parsedResponse.get("key_differences");
                    if (differencesNode.isArray()) {
                        for (JsonNode diff : differencesNode) {
                            keyDifferences.add(diff.asText());
                        }
                    }
                }
                
                // 提取场景评分
                Double sceneAScore = parsedResponse.has("sceneA_score") ? parsedResponse.get("sceneA_score").asDouble() : null;
                Double sceneBScore = parsedResponse.has("sceneB_score") ? parsedResponse.get("sceneB_score").asDouble() : null;
                String dimensionAnalysis = parsedResponse.has("dimension_analysis") ? parsedResponse.get("dimension_analysis").asText() : null;
                
                // 使用API返回的confidence作为最终置信度分数
                double finalConfidenceScore = confidence > 0 ? confidence / 100.0 : confidenceScore;
                
                // 验证响应的有效性
                if (isValidAiResponse(winner, reasoning, sceneAAnalysis, sceneBAnalysis, sceneAScore, sceneBScore)) {
                    return new QwenVLResponse(true, responseText, finalConfidenceScore, 
                                             winner, reasoning, sceneAAnalysis, sceneBAnalysis, keyDifferences,
                                             sceneAScore, sceneBScore, dimensionAnalysis);
                } else {
                    return new QwenVLResponse(false, "AI响应数据不完整或无效", 0.0);
                }
                
            } catch (Exception jsonParseError) {
                logger.warn("无法解析JSON响应，返回原始文本: {}", jsonParseError.getMessage());
                logger.debug("原始响应内容: {}", responseText);
                return new QwenVLResponse(true, responseText, confidenceScore);
            }
            
        } catch (Exception e) {
            logger.error("响应解析失败", e);
            return new QwenVLResponse(false, "响应解析失败: " + e.getMessage(), 0.0);
        }
    }
    
    /**
     * 从响应文本中提取JSON内容
     */
    private String extractJsonContent(String responseText) {
        // 寻找JSON开始和结束标记
        int startIndex = responseText.indexOf("{");
        int endIndex = responseText.lastIndexOf("}");
        
        if (startIndex != -1 && endIndex != -1 && endIndex > startIndex) {
            return responseText.substring(startIndex, endIndex + 1);
        }
        
        return responseText;
    }
    
    /**
     * 验证AI响应的有效性
     */
    private boolean isValidAiResponse(String winner, String reasoning, String sceneAAnalysis, 
                                     String sceneBAnalysis, Double sceneAScore, Double sceneBScore) {
        // 检查基本字段是否存在
        if (winner == null || reasoning == null || reasoning.trim().isEmpty()) {
            logger.warn("AI响应缺少基本字段: winner={}, reasoning={}", winner, reasoning);
            return false;
        }
        
        // 检查获胜者是否有效
        if (!"A".equals(winner) && !"B".equals(winner) && !"DRAW".equals(winner)) {
            logger.warn("AI响应获胜者无效: {}", winner);
            return false;
        }
        
        // 检查评分是否有效
        if (sceneAScore == null || sceneBScore == null) {
            logger.warn("AI响应缺少评分数据: sceneA={}, sceneB={}", sceneAScore, sceneBScore);
            return false;
        }
        
        // 检查评分范围
        if (sceneAScore < 1.0 || sceneAScore > 5.0 || sceneBScore < 1.0 || sceneBScore > 5.0) {
            logger.warn("AI响应评分超出范围: sceneA={}, sceneB={}", sceneAScore, sceneBScore);
            return false;
        }
        
        // 检查分析内容
        if (sceneAAnalysis == null || sceneAAnalysis.trim().isEmpty() || 
            sceneBAnalysis == null || sceneBAnalysis.trim().isEmpty()) {
            logger.warn("AI响应缺少场景分析内容");
            return false;
        }
        
        // 检查推理内容长度
        if (reasoning.length() < 10) {
            logger.warn("AI响应推理内容过短: {}", reasoning.length());
            return false;
        }
        
        return true;
    }
    
    /**
     * 计算置信度分数
     */
    private double calculateConfidenceScore(JsonNode usageNode, String responseText) {
        if (usageNode == null) {
            return 0.8; // 默认置信度
        }
        
        // 基于使用情况和响应长度计算置信度
        double baseScore = 0.8;
        
        // 检查响应长度 - 更长的响应通常更详细
        if (responseText.length() > 500) {
            baseScore += 0.1;
        } else if (responseText.length() < 100) {
            baseScore -= 0.1;
        }
        
        // 检查是否包含JSON格式
        if (responseText.contains("{") && responseText.contains("}")) {
            baseScore += 0.05;
        }
        
        return Math.max(0.1, Math.min(1.0, baseScore));
    }
    
    /**
     * 验证API连接状态
     */
    public Mono<Boolean> validateApiConnection() {
        logger.info("正在验证Qwen-VL-Plus API连接状态...");
        
        // 构建简单的测试请求
        Map<String, Object> testRequest = new HashMap<>();
        testRequest.put("model", qwenModel);
        
        Map<String, Object> input = new HashMap<>();
        List<Map<String, Object>> messages = new ArrayList<>();
        Map<String, Object> message = new HashMap<>();
        message.put("role", "user");
        message.put("content", "请回复'连接成功'");
        messages.add(message);
        input.put("messages", messages);
        testRequest.put("input", input);
        
        Map<String, Object> parameters = new HashMap<>();
        parameters.put("result_format", "message");
        parameters.put("max_tokens", 20);
        parameters.put("temperature", 0.1);
        testRequest.put("parameters", parameters);
        
        return webClientInstance.post()
            .contentType(MediaType.APPLICATION_JSON)
            .bodyValue(testRequest)
            .retrieve()
            .bodyToMono(String.class)
            .map(response -> {
                try {
                    JsonNode rootNode = objectMapper.readTree(response);
                    boolean isValid = !rootNode.has("code") || rootNode.get("code").asText().equals("200");
                    if (isValid && rootNode.has("output")) {
                        logger.info("Qwen-VL-Plus API连接验证成功");
                    } else {
                        logger.warn("Qwen-VL-Plus API连接验证失败: 响应格式不正确");
                        logger.debug("API响应: {}", response);
                    }
                    return isValid;
                } catch (Exception e) {
                    logger.error("解析API验证响应失败", e);
                    return false;
                }
            })
            .onErrorResume(throwable -> {
                logger.error("Qwen-VL-Plus API连接验证失败", throwable);
                if (throwable instanceof WebClientResponseException) {
                    WebClientResponseException webEx = (WebClientResponseException) throwable;
                    logger.error("HTTP状态: {}, 响应体: {}", webEx.getStatusCode(), webEx.getResponseBodyAsString());
                }
                return Mono.just(false);
            });
    }
    
    /**
     * Qwen-VL-Plus API响应包装类
     */
    public static class QwenVLResponse {
        private final boolean success;
        private final String content;
        private final double confidenceScore;
        private final String winner;
        private final String reasoning;
        private final String sceneAAnalysis;
        private final String sceneBAnalysis;
        private final List<String> keyDifferences;
        private final Double sceneAScore;
        private final Double sceneBScore;
        private final String dimensionAnalysis;
        
        public QwenVLResponse(boolean success, String content, double confidenceScore) {
            this.success = success;
            this.content = content;
            this.confidenceScore = confidenceScore;
            this.winner = null;
            this.reasoning = null;
            this.sceneAAnalysis = null;
            this.sceneBAnalysis = null;
            this.keyDifferences = null;
            this.sceneAScore = null;
            this.sceneBScore = null;
            this.dimensionAnalysis = null;
        }
        
        public QwenVLResponse(boolean success, String content, double confidenceScore, 
                              String winner, String reasoning, String sceneAAnalysis, 
                              String sceneBAnalysis, List<String> keyDifferences,
                              Double sceneAScore, Double sceneBScore, String dimensionAnalysis) {
            this.success = success;
            this.content = content;
            this.confidenceScore = confidenceScore;
            this.winner = winner;
            this.reasoning = reasoning;
            this.sceneAAnalysis = sceneAAnalysis;
            this.sceneBAnalysis = sceneBAnalysis;
            this.keyDifferences = keyDifferences;
            this.sceneAScore = sceneAScore;
            this.sceneBScore = sceneBScore;
            this.dimensionAnalysis = dimensionAnalysis;
        }
        
        public boolean isSuccess() { return success; }
        public String getContent() { return content; }
        public double getConfidenceScore() { return confidenceScore; }
        public String getWinner() { return winner; }
        public String getReasoning() { return reasoning; }
        public String getSceneAAnalysis() { return sceneAAnalysis; }
        public String getSceneBAnalysis() { return sceneBAnalysis; }
        public List<String> getKeyDifferences() { return keyDifferences; }
        public Double getSceneAScore() { return sceneAScore; }
        public Double getSceneBScore() { return sceneBScore; }
        public String getDimensionAnalysis() { return dimensionAnalysis; }
    }
}