package com.example.elo_rating_app.service;

import com.example.elo_rating_app.model.AiEvaluationResult;
import com.example.elo_rating_app.model.ImageSample;
import com.example.elo_rating_app.model.StreetSemanticData;
import com.example.elo_rating_app.model.StreetSeparationData;
import com.example.elo_rating_app.repository.AiEvaluationResultRepository;
import com.example.elo_rating_app.repository.ImageSampleRepository;
import com.example.elo_rating_app.repository.StreetSemanticDataRepository;
import com.example.elo_rating_app.repository.StreetSeparationDataRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import reactor.core.publisher.Mono;

import java.time.LocalDateTime;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

@Service
@Transactional
public class AiEvaluationService {

    @Autowired
    private QwenVLApiService qwenVLApiService; // 替换为QwenVL API服务

    @Autowired
    private PromptEngineService promptEngineService;

    @Autowired
    private DataProcessingService dataProcessingService;

    @Autowired
    private EloRatingService eloRatingService;

    @Autowired
    private ImageSampleRepository imageRepository;

    @Autowired
    private StreetSemanticDataRepository semanticDataRepository;

    @Autowired
    private StreetSeparationDataRepository separationDataRepository;

    @Autowired
    private AiEvaluationResultRepository aiEvaluationResultRepository;

    // 结果解析的正则表达式
    private static final Pattern WINNER_PATTERN = Pattern.compile("胜出场景：\\s*(left|right|draw)", Pattern.CASE_INSENSITIVE);
    private static final Pattern CONFIDENCE_PATTERN = Pattern.compile("置信度：\\s*([0-9.]+)");
    private static final Pattern SCORE_PATTERN = Pattern.compile("([^：]+)：\\s*([1-5])分");

    /**
     * 执行AI评估
     */
    public Mono<AiEvaluationResult> evaluateImagePair(Long image1Id, Long image2Id, String dimension) {
        return Mono.fromCallable(() -> {
            long startTime = System.currentTimeMillis();

            // 获取图像数据
            ImageSample image1 = imageRepository.findById(image1Id)
                    .orElseThrow(() -> new RuntimeException("Image1 not found: " + image1Id));
            ImageSample image2 = imageRepository.findById(image2Id)
                    .orElseThrow(() -> new RuntimeException("Image2 not found: " + image2Id));

            // 创建评估结果记录
            AiEvaluationResult result = new AiEvaluationResult(image1Id, image2Id, dimension);
            result.setEvaluationTime(LocalDateTime.now());

            // 准备上下文数据
            Map<String, Object> contextData = prepareContextData(image1, image2);

            // 生成提示词
            String prompt = promptEngineService.generatePrompt(dimension, contextData);

            // 设置数据可用性标志
            result.setSemanticDataAvailable(contextData.containsKey("semantic"));
            result.setSeparationDataAvailable(contextData.containsKey("safety"));
            result.setDataQualityScore(calculateDataQualityScore(contextData));

            return result;
        }).flatMap(result -> {
            long startTime = System.currentTimeMillis();

            // 获取图像数据
            ImageSample image1 = imageRepository.findById(image1Id).orElse(null);
            ImageSample image2 = imageRepository.findById(image2Id).orElse(null);

            if (image1 == null || image2 == null) {
                return Mono.error(new RuntimeException("Image not found"));
            }

            // 准备上下文数据
            Map<String, Object> contextData = prepareContextData(image1, image2);

            // 生成提示词
            String prompt = promptEngineService.generatePrompt(dimension, contextData);

            // 调用Qwen-VL API
            return qwenVLApiService.analyzeImageComparison(
                    image1.getFilename(),
                    image2.getFilename(),
                    prompt,
                    contextData
            ).map(qwenResponse -> {
                long endTime = System.currentTimeMillis();
                result.setProcessingTimeMs(endTime - startTime);

                if (qwenResponse.isSuccess()) {
                    // 解析结构化AI响应
                    parseStructuredAiResponse(result, qwenResponse);
                    result.setConfidenceScore(qwenResponse.getConfidenceScore());
                    result.setAiReasoning(qwenResponse.getReasoning() != null ? qwenResponse.getReasoning() : qwenResponse.getContent());
                } else {
                    // AI评估失败时，不设置获胜者和评分
                    result.setWinnerId(null);
                    result.setIsDraw(true);
                    result.setConfidenceScore(0.0);
                    result.setAiReasoning("AI评估失败: " + qwenResponse.getContent());
                    // 不设置评分，让其保持为null
                }

                // 保存结果
                return aiEvaluationResultRepository.save(result);
            });
        });
    }

    /**
     * 批量AI评估（所有维度）
     */
    public Mono<List<AiEvaluationResult>> evaluateImagePairAllDimensions(Long image1Id, Long image2Id) {
        String[] dimensions = {"ridability", "accessibility", "safety", "comfort", "pleasantness"};

        List<Mono<AiEvaluationResult>> evaluations = new ArrayList<>();
        for (String dimension : dimensions) {
            evaluations.add(evaluateImagePair(image1Id, image2Id, dimension));
        }

        return Mono.zip(evaluations, results -> {
            List<AiEvaluationResult> evaluationResults = new ArrayList<>();
            for (Object result : results) {
                evaluationResults.add((AiEvaluationResult) result);
            }
            return evaluationResults;
        });
    }

    /**
     * 准备上下文数据
     */
    private Map<String, Object> prepareContextData(ImageSample image1, ImageSample image2) {
        Map<String, Object> contextData = new HashMap<>();

        // 获取语义分析数据
        List<StreetSemanticData> semanticDataList = semanticDataRepository.findAll();
        List<StreetSeparationData> separationDataList = separationDataRepository.findAll();

        // 为图像1准备数据
        Map<String, Object> image1Data = dataProcessingService.coupleDataForImage(image1, semanticDataList, separationDataList);
        Map<String, Object> image1Standardized = dataProcessingService.standardizeForAI(image1Data);

        // 为图像2准备数据
        Map<String, Object> image2Data = dataProcessingService.coupleDataForImage(image2, semanticDataList, separationDataList);
        Map<String, Object> image2Standardized = dataProcessingService.standardizeForAI(image2Data);

        // 合并数据
        if (image1Standardized.containsKey("semantic") || image2Standardized.containsKey("semantic")) {
            contextData.put("semantic", mergeSemanticsData(image1Standardized, image2Standardized));
        }

        if (image1Standardized.containsKey("safety") || image2Standardized.containsKey("safety")) {
            contextData.put("safety", mergeSafetyData(image1Standardized, image2Standardized));
        }

        return contextData;
    }

    /**
     * 合并语义分析数据
     */
    private Map<String, Object> mergeSemanticsData(Map<String, Object> image1Data, Map<String, Object> image2Data) {
        Map<String, Object> merged = new HashMap<>();

        if (image1Data.containsKey("semantic")) {
            merged.put("image1", image1Data.get("semantic"));
        }

        if (image2Data.containsKey("semantic")) {
            merged.put("image2", image2Data.get("semantic"));
        }

        return merged;
    }

    /**
     * 合并安全数据
     */
    private Map<String, Object> mergeSafetyData(Map<String, Object> image1Data, Map<String, Object> image2Data) {
        Map<String, Object> merged = new HashMap<>();

        if (image1Data.containsKey("safety")) {
            merged.put("image1", image1Data.get("safety"));
        }

        if (image2Data.containsKey("safety")) {
            merged.put("image2", image2Data.get("safety"));
        }

        return merged;
    }

    /**
     * 计算数据质量评分
     */
    private Double calculateDataQualityScore(Map<String, Object> contextData) {
        double score = 0.0;

        if (contextData.containsKey("semantic")) {
            score += 0.5;
        }

        if (contextData.containsKey("safety")) {
            score += 0.5;
        }

        return score;
    }

    /**
     * 解析结构化AI响应（修改为适配QwenVL响应）
     */
    private void parseStructuredAiResponse(AiEvaluationResult result, QwenVLApiService.QwenVLResponse qwenResponse) {
        try {
            // 如果有结构化数据，优先使用结构化数据
            if (qwenResponse.getWinner() != null) {
                String winner = qwenResponse.getWinner().toUpperCase();
                switch (winner) {
                    case "A":
                        result.setWinnerId(result.getImage1Id());
                        result.setIsDraw(false);
                        break;
                    case "B":
                        result.setWinnerId(result.getImage2Id());
                        result.setIsDraw(false);
                        break;
                    case "DRAW":
                        result.setWinnerId(null);
                        result.setIsDraw(true);
                        break;
                    default:
                        result.setWinnerId(null);
                        result.setIsDraw(true);
                        break;
                }
            } else {
                // 回退到原始文本解析
                parseAiResponse(result, qwenResponse.getContent());
                return;
            }

            // 设置分析内容
            if (qwenResponse.getSceneAAnalysis() != null) {
                result.setImage1Analysis(qwenResponse.getSceneAAnalysis());
            }

            if (qwenResponse.getSceneBAnalysis() != null) {
                result.setImage2Analysis(qwenResponse.getSceneBAnalysis());
            }

            // 设置关键差异
            if (qwenResponse.getKeyDifferences() != null && !qwenResponse.getKeyDifferences().isEmpty()) {
                result.setKeyDifferences(String.join("; ", qwenResponse.getKeyDifferences()));
            }

            // 设置推理内容
            if (qwenResponse.getReasoning() != null) {
                result.setAiReasoning(qwenResponse.getReasoning());
            }

            // 设置基于AI分析的实际评分
            setDimensionScores(result, qwenResponse);

        } catch (Exception e) {
            // 解析失败时回退到原始文本解析
            parseAiResponse(result, qwenResponse.getContent());
        }
    }

    /**
     * 设置基于AI分析的维度评分（修改为适配QwenVL响应）
     */
    private void setDimensionScores(AiEvaluationResult result, QwenVLApiService.QwenVLResponse qwenResponse) {
        // 只有在AI成功返回评分时才设置评分
        if (qwenResponse.getSceneAScore() != null && qwenResponse.getSceneBScore() != null) {
            Double sceneAScore = qwenResponse.getSceneAScore();
            Double sceneBScore = qwenResponse.getSceneBScore();

            // 根据当前评估的维度设置相应的评分
            String dimension = result.getDimension().toLowerCase();

            // 只设置当前评估维度的评分，其他维度保持null
            switch (dimension) {
                case "ridability":
                case "feasibility":
                    result.setImage1RidabilityScore(sceneAScore);
                    result.setImage2RidabilityScore(sceneBScore);
                    break;
                case "accessibility":
                    result.setImage1AccessibilityScore(sceneAScore);
                    result.setImage2AccessibilityScore(sceneBScore);
                    break;
                case "safety":
                    result.setImage1SafetyScore(sceneAScore);
                    result.setImage2SafetyScore(sceneBScore);
                    break;
                case "comfort":
                    result.setImage1ComfortScore(sceneAScore);
                    result.setImage2ComfortScore(sceneBScore);
                    break;
                case "pleasantness":
                    result.setImage1PleasantnessScore(sceneAScore);
                    result.setImage2PleasantnessScore(sceneBScore);
                    break;
            }
        } else {
            // 如果没有有效的AI评分，不设置任何评分（保持null）
            result.setAiReasoning((result.getAiReasoning() != null ? result.getAiReasoning() : "") +
                    "\n警告：AI未返回有效评分");
        }

        // 设置数据质量评分（基于当前维度是否有语义和分隔数据）
        double dataQualityScore = 0.0;
        if (result.getSemanticDataAvailable() != null && result.getSemanticDataAvailable()) {
            dataQualityScore += 0.5;
        }
        if (result.getSeparationDataAvailable() != null && result.getSeparationDataAvailable()) {
            dataQualityScore += 0.5;
        }
        result.setDataQualityScore(dataQualityScore);

        // 如果有维度分析，添加到推理中
        if (qwenResponse.getDimensionAnalysis() != null) {
            String currentReasoning = result.getAiReasoning() != null ? result.getAiReasoning() : "";
            result.setAiReasoning(currentReasoning + "\n\n维度专业分析：" + qwenResponse.getDimensionAnalysis());
        }
    }

    /**
     * 解析AI响应（原始文本解析方法作为回退）
     */
    private void parseAiResponse(AiEvaluationResult result, String aiResponse) {
        try {
            // 解析获胜者
            Matcher winnerMatcher = WINNER_PATTERN.matcher(aiResponse);
            if (winnerMatcher.find()) {
                String winner = winnerMatcher.group(1).toLowerCase();
                switch (winner) {
                    case "left":
                        result.setWinnerId(result.getImage1Id());
                        result.setIsDraw(false);
                        break;
                    case "right":
                        result.setWinnerId(result.getImage2Id());
                        result.setIsDraw(false);
                        break;
                    case "draw":
                        result.setWinnerId(null); // 平局时不设置获胜者
                        result.setIsDraw(true);
                        break;
                }
            } else {
                // 如果没有找到获胜者，设置为无效评估
                result.setWinnerId(null);
                result.setIsDraw(true);
            }

            // 解析置信度
            Matcher confidenceMatcher = CONFIDENCE_PATTERN.matcher(aiResponse);
            if (confidenceMatcher.find()) {
                double confidence = Double.parseDouble(confidenceMatcher.group(1));
                result.setConfidenceScore(Math.max(0.0, Math.min(1.0, confidence)));
            }

            // 解析各项评分
            parseScores(result, aiResponse);

            // 提取关键信息
            extractKeyInformation(result, aiResponse);

        } catch (Exception e) {
            // 解析失败时的默认处理
            result.setWinnerId(null);
            result.setIsDraw(true);
            result.setConfidenceScore(0.0);
            result.setAiReasoning("响应解析失败: " + e.getMessage());
        }
    }

    /**
     * 解析各项评分
     */
    private void parseScores(AiEvaluationResult result, String aiResponse) {
        // 根据维度解析相应的评分
        String dimension = result.getDimension();

        // 使用正则表达式匹配评分
        Matcher scoreMatcher = SCORE_PATTERN.matcher(aiResponse);
        while (scoreMatcher.find()) {
            String scoreType = scoreMatcher.group(1).trim();
            double score = Double.parseDouble(scoreMatcher.group(2));

            // 根据维度和评分类型设置相应的分数
            setDimensionScore(result, dimension, scoreType, score);
        }
    }

    /**
     * 设置维度评分
     */
    private void setDimensionScore(AiEvaluationResult result, String dimension, String scoreType, double score) {
        boolean isImage1 = scoreType.contains("左侧");

        switch (dimension.toLowerCase()) {
            case "ridability":
                if (isImage1) {
                    result.setImage1RidabilityScore(score);
                } else {
                    result.setImage2RidabilityScore(score);
                }
                break;
            case "accessibility":
                if (isImage1) {
                    result.setImage1AccessibilityScore(score);
                } else {
                    result.setImage2AccessibilityScore(score);
                }
                break;
            case "safety":
                if (isImage1) {
                    result.setImage1SafetyScore(score);
                } else {
                    result.setImage2SafetyScore(score);
                }
                break;
            case "comfort":
                if (isImage1) {
                    result.setImage1ComfortScore(score);
                } else {
                    result.setImage2ComfortScore(score);
                }
                break;
            case "pleasantness":
                if (isImage1) {
                    result.setImage1PleasantnessScore(score);
                } else {
                    result.setImage2PleasantnessScore(score);
                }
                break;
        }
    }

    /**
     * 提取关键信息
     */
    private void extractKeyInformation(AiEvaluationResult result, String aiResponse) {
        // 提取左侧场景分析
        String leftAnalysis = extractSectionContent(aiResponse, "左侧场景分析：", "右侧场景分析：");
        result.setImage1Analysis(leftAnalysis);

        // 提取右侧场景分析
        String rightAnalysis = extractSectionContent(aiResponse, "右侧场景分析：", "比较结果：");
        result.setImage2Analysis(rightAnalysis);

        // 提取主要差异
        String keyDifferences = extractSectionContent(aiResponse, "主要差异：", "置信度：");
        result.setKeyDifferences(keyDifferences);
    }

    /**
     * 提取段落内容
     */
    private String extractSectionContent(String text, String startMarker, String endMarker) {
        try {
            int startIndex = text.indexOf(startMarker);
            if (startIndex == -1) return "";

            startIndex += startMarker.length();
            int endIndex = text.indexOf(endMarker, startIndex);
            if (endIndex == -1) endIndex = text.length();

            return text.substring(startIndex, endIndex).trim();
        } catch (Exception e) {
            return "";
        }
    }

    /**
     * 更新ELO评分（基于AI评估结果）
     */
    public void updateEloRatingsFromAi(AiEvaluationResult aiResult) {
        // 只有在AI成功分析并产生有效获胜者时才更新ELO评分
        if (aiResult.getWinnerId() != null && !aiResult.getIsDraw()) {
            Long winnerId = aiResult.getWinnerId();
            Long loserId = aiResult.getWinnerId().equals(aiResult.getImage1Id()) ?
                    aiResult.getImage2Id() : aiResult.getImage1Id();

            eloRatingService.updateEloRatings(winnerId, loserId, aiResult.getDimension(), false);
        } else if (aiResult.getIsDraw() && aiResult.getWinnerId() == null) {
            // 真正的平局情况（AI分析了但认为无法判断）
            eloRatingService.updateEloRatings(aiResult.getImage1Id(), aiResult.getImage2Id(), aiResult.getDimension(), true);
        }
        // 如果AI评估失败或无效，不更新ELO评分
    }

    /**
     * 获取AI评估统计信息
     */
    public Map<String, Object> getAiEvaluationStats() {
        Map<String, Object> stats = new HashMap<>();

        // 今日评估总数
        Long todayCount = aiEvaluationResultRepository.countTodayResults();
        stats.put("todayEvaluations", todayCount != null ? todayCount : 0);

        // 各维度评估数量
        List<Object[]> dimensionCounts = aiEvaluationResultRepository.countByDimension();
        Map<String, Long> dimensionStats = new HashMap<>();
        for (Object[] count : dimensionCounts) {
            dimensionStats.put((String) count[0], (Long) count[1]);
        }
        stats.put("dimensionStats", dimensionStats);

        // 置信度统计
        List<Object[]> confidenceStats = aiEvaluationResultRepository.getConfidenceScoreStatistics();
        if (!confidenceStats.isEmpty()) {
            Object[] confidenceStat = confidenceStats.get(0);
            stats.put("averageConfidence", confidenceStat[0]);
            stats.put("minConfidence", confidenceStat[1]);
            stats.put("maxConfidence", confidenceStat[2]);
        }

        // 处理时间统计
        List<Object[]> processingStats = aiEvaluationResultRepository.getProcessingTimeStatistics();
        if (!processingStats.isEmpty()) {
            Object[] processingStat = processingStats.get(0);
            stats.put("averageProcessingTime", processingStat[0]);
            stats.put("minProcessingTime", processingStat[1]);
            stats.put("maxProcessingTime", processingStat[2]);
        }

        return stats;
    }

    /**
     * 验证AI服务状态（修改为调用QwenVL API）
     */
    public Mono<Boolean> validateAiService() {
        return qwenVLApiService.validateApiConnection();
    }
}