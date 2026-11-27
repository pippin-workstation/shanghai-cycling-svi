package com.example.elo_rating_app.service;

import org.springframework.stereotype.Service;

import java.util.Map;

@Service
public class PromptEngineService {
    
    /**
     * 生成指定维度的评估提示词
     */
    public String generatePrompt(String dimension, Map<String, Object> contextData) {
        switch (dimension.toLowerCase()) {
            case "ridability":
            case "feasibility":
                return generateRidabilityPrompt(contextData);
            case "accessibility":
                return generateAccessibilityPrompt(contextData);
            case "safety":
                return generateSafetyPrompt(contextData);
            case "comfort":
                return generateComfortPrompt(contextData);
            case "pleasantness":
                return generatePleasantnessPrompt(contextData);
            default:
                throw new IllegalArgumentException("Unknown dimension: " + dimension);
        }
    }
    
    /**
     * 可骑行性维度提示词
     */
    private String generateRidabilityPrompt(Map<String, Object> contextData) {
        StringBuilder prompt = new StringBuilder();
        
        prompt.append("你是一位专业的城市规划师和交通工程专家。请比较两个街景场景的可骑行性。\n\n");
        
        prompt.append("**🚲 可骑行性评估重点：**\n");
        prompt.append("评估自行车道连续性，是否有连续的非机动车道等。\n");
        prompt.append("重点关注：\n");
        prompt.append("1. 自行车道的连续性\n");
        prompt.append("2. 非机动车道的完整程度\n");
        prompt.append("3. 自行车通行路径的连贯性\n\n");
        
        // 添加语义分割数据
        if (contextData.containsKey("semantic")) {
            prompt.append("**语义分割数据参考：**\n");
            Map<String, Object> semanticData = (Map<String, Object>) contextData.get("semantic");
            if (semanticData.containsKey("image1")) {
                prompt.append("场景A语义分析：").append(formatSemanticData(semanticData.get("image1"))).append("\n");
            }
            if (semanticData.containsKey("image2")) {
                prompt.append("场景B语义分析：").append(formatSemanticData(semanticData.get("image2"))).append("\n");
            }
            prompt.append("\n");
        }
        
        // 添加机非分隔数据
        if (contextData.containsKey("safety")) {
            prompt.append("**机非分隔安全数据参考：**\n");
            Map<String, Object> safetyData = (Map<String, Object>) contextData.get("safety");
            if (safetyData.containsKey("image1")) {
                prompt.append("场景A安全设施：").append(formatSafetyData(safetyData.get("image1"))).append("\n");
            }
            if (safetyData.containsKey("image2")) {
                prompt.append("场景B安全设施：").append(formatSafetyData(safetyData.get("image2"))).append("\n");
            }
            prompt.append("\n");
        }
        
        prompt.append("**认知记忆处理器要点：**\n");
        prompt.append("- 结合空间记忆中的地形认知和导航便利性\n");
        prompt.append("- 利用环境记忆中的物理可行性评估\n");
        prompt.append("- 考虑认知地图中的路径选择偏好\n\n");
        
        prompt.append("请基于以上专业知识和数据，客观分析两个场景：\n");
        prompt.append("1. 为场景A和场景B分别给出可骑行性评分（1-5分）\n");
        prompt.append("2. 选择可骑行性更高的场景作为获胜者\n");
        prompt.append("3. 提供详细的专业分析和评分理由\n");
        prompt.append("\n注意：评分标准为1分（很差）、2分（较差）、3分（一般）、4分（良好）、5分（优秀）");
        
        return prompt.toString();
    }
    
    /**
     * 可达性维度提示词
     */
    private String generateAccessibilityPrompt(Map<String, Object> contextData) {
        StringBuilder prompt = new StringBuilder();
        
        prompt.append("你是一位专业的城市规划师和可达性专家。请比较两个街景场景的可达性。\n\n");
        
        prompt.append("**🎯 可达性评估重点：**\n");
        prompt.append("评估可到达目的地丰富程度，商店、公共服务设施等。\n");
        prompt.append("重点关注：\n");
        prompt.append("1. 可到达目的地的丰富程度\n");
        prompt.append("2. 周边商店、商业设施的数量和种类\n");
        prompt.append("3. 公共服务设施（学校、医院、政府机构等）的可达性\n\n");
        
        // 添加语义分割数据
        if (contextData.containsKey("semantic")) {
            prompt.append("**语义分割数据参考：**\n");
            Map<String, Object> semanticData = (Map<String, Object>) contextData.get("semantic");
            if (semanticData.containsKey("image1")) {
                prompt.append("场景A语义分析：").append(formatSemanticData(semanticData.get("image1"))).append("\n");
            }
            if (semanticData.containsKey("image2")) {
                prompt.append("场景B语义分析：").append(formatSemanticData(semanticData.get("image2"))).append("\n");
            }
            prompt.append("\n");
        }
        
        // 添加机非分隔数据
        if (contextData.containsKey("safety")) {
            prompt.append("**机非分隔安全数据参考：**\n");
            Map<String, Object> safetyData = (Map<String, Object>) contextData.get("safety");
            if (safetyData.containsKey("image1")) {
                prompt.append("场景A安全设施：").append(formatSafetyData(safetyData.get("image1"))).append("\n");
            }
            if (safetyData.containsKey("image2")) {
                prompt.append("场景B安全设施：").append(formatSafetyData(safetyData.get("image2"))).append("\n");
            }
            prompt.append("\n");
        }
        
        prompt.append("**认知记忆处理器要点：**\n");
        prompt.append("- 结合目的地记忆中的功能多样性和可达性评估\n");
        prompt.append("- 利用空间记忆中的位置记忆强度和导航相关性\n");
        prompt.append("- 考虑认知网络中的空间-目的地连接强度\n\n");
        
        prompt.append("请基于以上专业知识和数据，客观分析两个场景：\n");
        prompt.append("1. 为场景A和场景B分别给出可达性评分（1-5分）\n");
        prompt.append("2. 选择可达性更高的场景作为获胜者\n");
        prompt.append("3. 提供详细的专业分析和评分理由\n");
        prompt.append("\n注意：评分标准为1分（很差）、2分（较差）、3分（一般）、4分（良好）、5分（优秀）");
        
        return prompt.toString();
    }
    
    /**
     * 安全性维度提示词
     */
    private String generateSafetyPrompt(Map<String, Object> contextData) {
        StringBuilder prompt = new StringBuilder();
        
        prompt.append("你是一位专业的城市规划师和交通安全专家。请比较两个街景场景的安全性。\n\n");
        
        prompt.append("**🛡️ 安全性评估重点：**\n");
        prompt.append("评估机非车道分隔类型，护栏、绿化带等安全设施。\n");
        prompt.append("重点关注：\n");
        prompt.append("1. 机非车道分隔类型和质量\n");
        prompt.append("2. 护栏等物理分隔设施\n");
        prompt.append("3. 绿化带等安全设施\n");
        prompt.append("4. 其他安全保障措施\n\n");
        
        // 添加语义分割数据
        if (contextData.containsKey("semantic")) {
            prompt.append("**语义分割数据参考：**\n");
            Map<String, Object> semanticData = (Map<String, Object>) contextData.get("semantic");
            if (semanticData.containsKey("image1")) {
                prompt.append("场景A语义分析：").append(formatSemanticData(semanticData.get("image1"))).append("\n");
            }
            if (semanticData.containsKey("image2")) {
                prompt.append("场景B语义分析：").append(formatSemanticData(semanticData.get("image2"))).append("\n");
            }
            prompt.append("\n");
        }
        
        // 添加机非分隔数据（对安全性特别重要）
        if (contextData.containsKey("safety")) {
            prompt.append("**机非分隔安全数据参考（重要评估依据）：**\n");
            Map<String, Object> safetyData = (Map<String, Object>) contextData.get("safety");
            if (safetyData.containsKey("image1")) {
                prompt.append("场景A安全设施：").append(formatSafetyData(safetyData.get("image1"))).append("\n");
            }
            if (safetyData.containsKey("image2")) {
                prompt.append("场景B安全设施：").append(formatSafetyData(safetyData.get("image2"))).append("\n");
            }
            prompt.append("\n⭐ **机非分隔安全加权提示**：\n");
            prompt.append("- 绿化带分隔应获得 +1.0分 安全性加权\n");
            prompt.append("- 护栏分隔应获得 +0.8分 安全性加权\n");
            prompt.append("- 标线分隔应获得 +0.5分 安全性加权\n\n");
        }
        
        prompt.append("**认知记忆处理器要点：**\n");
        prompt.append("- 结合环境记忆中的安全感知和分隔安全性评估\n");
        prompt.append("- 利用空间记忆中的风险认知和安全地标识别\n");
        prompt.append("- 考虑认知网络中的安全-舒适度关联强度\n\n");
        
        prompt.append("请基于以上专业知识和数据，客观分析两个场景：\n");
        prompt.append("1. 为场景A和场景B分别给出安全性评分（1-5分）\n");
        prompt.append("2. 选择安全性更高的场景作为获胜者\n");
        prompt.append("3. 提供详细的专业分析和评分理由\n");
        prompt.append("\n注意：评分标准为1分（很差）、2分（较差）、3分（一般）、4分（良好）、5分（优秀）");
        
        return prompt.toString();
    }
    
    /**
     * 舒适性维度提示词
     */
    private String generateComfortPrompt(Map<String, Object> contextData) {
        StringBuilder prompt = new StringBuilder();
        
        prompt.append("你是一位专业的城市规划师和环境设计专家。请比较两个街景场景的舒适性。\n\n");
        
        prompt.append("**😌 舒适性评估重点：**\n");
        prompt.append("评估建筑围合度的适宜程度，建筑围合度适度，提高骑行舒适性。\n");
        prompt.append("重点关注：\n");
        prompt.append("1. 建筑围合度的适宜程度\n");
        prompt.append("2. 建筑围合对骑行舒适性的影响\n");
        prompt.append("3. 空间尺度的适宜性\n\n");
        
        // 添加语义分割数据（对舒适性特别重要）
        if (contextData.containsKey("semantic")) {
            prompt.append("**语义分割数据参考（重要评估依据）：**\n");
            Map<String, Object> semanticData = (Map<String, Object>) contextData.get("semantic");
            if (semanticData.containsKey("image1")) {
                prompt.append("场景A语义分析：").append(formatSemanticData(semanticData.get("image1"))).append("\n");
            }
            if (semanticData.containsKey("image2")) {
                prompt.append("场景B语义分析：").append(formatSemanticData(semanticData.get("image2"))).append("\n");
            }
            prompt.append("\n⭐ **绿化围合度加权提示**：\n");
            prompt.append("- 高绿化覆盖率(>30%)在舒适性维度应获得 +0.5-1.0分 加权\n");
            prompt.append("- 自然环境复合效应：高绿化+低建筑密度+开阔天空的组合应获得双重加分\n\n");
        }
        
        // 添加机非分隔数据
        if (contextData.containsKey("safety")) {
            prompt.append("**机非分隔安全数据参考：**\n");
            Map<String, Object> safetyData = (Map<String, Object>) contextData.get("safety");
            if (safetyData.containsKey("image1")) {
                prompt.append("场景A安全设施：").append(formatSafetyData(safetyData.get("image1"))).append("\n");
            }
            if (safetyData.containsKey("image2")) {
                prompt.append("场景B安全设施：").append(formatSafetyData(safetyData.get("image2"))).append("\n");
            }
            prompt.append("\n");
        }
        
        prompt.append("**认知记忆处理器要点：**\n");
        prompt.append("- 结合环境记忆中的舒适度记忆和绿化愉悦感评估\n");
        prompt.append("- 利用空间记忆中的空间围合感和心理效应分析\n");
        prompt.append("- 考虑认知网络中的自然-舒适度情感共鸣\n\n");
        
        prompt.append("请基于以上专业知识和数据，客观分析两个场景：\n");
        prompt.append("1. 为场景A和场景B分别给出舒适性评分（1-5分）\n");
        prompt.append("2. 选择舒适性更高的场景作为获胜者\n");
        prompt.append("3. 提供详细的专业分析和评分理由\n");
        prompt.append("\n注意：评分标准为1分（很差）、2分（较差）、3分（一般）、4分（良好）、5分（优秀）");
        
        return prompt.toString();
    }
    
    /**
     * 愉悦性维度提示词
     */
    private String generatePleasantnessPrompt(Map<String, Object> contextData) {
        StringBuilder prompt = new StringBuilder();
        
        prompt.append("你是一位专业的城市规划师和景观美学专家。请比较两个街景场景的愉悦性。\n\n");
        
        prompt.append("**🌳 愉悦性评估重点：**\n");
        prompt.append("评估街边绿化丰富程度，树荫、草坪、行道树等。\n");
        prompt.append("重点关注：\n");
        prompt.append("1. 街边绿化的丰富程度\n");
        prompt.append("2. 树荫覆盖情况\n");
        prompt.append("3. 草坪、绿地的分布\n");
        prompt.append("4. 行道树等绿化设施\n\n");
        
        // 添加语义分割数据（对愉悦性特别重要）
        if (contextData.containsKey("semantic")) {
            prompt.append("**语义分割数据参考（重要评估依据）：**\n");
            Map<String, Object> semanticData = (Map<String, Object>) contextData.get("semantic");
            if (semanticData.containsKey("image1")) {
                prompt.append("场景A语义分析：").append(formatSemanticData(semanticData.get("image1"))).append("\n");
            }
            if (semanticData.containsKey("image2")) {
                prompt.append("场景B语义分析：").append(formatSemanticData(semanticData.get("image2"))).append("\n");
            }
            prompt.append("\n⭐ **绿化愉悦度加权提示**：\n");
            prompt.append("- 高绿化覆盖率(>30%)在愉悦性维度应获得显著加分(+0.5-1.0分)\n");
            prompt.append("- 自然环境复合效应：高绿化+低建筑密度+开阔天空的组合应在愉悦性上获得双重加分\n\n");
        }
        
        // 添加机非分隔数据
        if (contextData.containsKey("safety")) {
            prompt.append("**机非分隔安全数据参考：**\n");
            Map<String, Object> safetyData = (Map<String, Object>) contextData.get("safety");
            if (safetyData.containsKey("image1")) {
                prompt.append("场景A安全设施：").append(formatSafetyData(safetyData.get("image1"))).append("\n");
            }
            if (safetyData.containsKey("image2")) {
                prompt.append("场景B安全设施：").append(formatSafetyData(safetyData.get("image2"))).append("\n");
            }
            prompt.append("\n");
        }
        
        prompt.append("**认知记忆处理器要点：**\n");
        prompt.append("- 结合环境记忆中的绿化愉悦感和心理恢复性评估\n");
        prompt.append("- 利用空间记忆中的情感倾向和美学地标识别\n");
        prompt.append("- 考虑认知网络中的情感共鸣度和记忆强度\n\n");
        
        prompt.append("请基于以上专业知识和数据，客观分析两个场景：\n");
        prompt.append("1. 为场景A和场景B分别给出愉悦性评分（1-5分）\n");
        prompt.append("2. 选择愉悦性更高的场景作为获胜者\n");
        prompt.append("3. 提供详细的专业分析和评分理由\n");
        prompt.append("\n注意：评分标准为1分（很差）、2分（较差）、3分（一般）、4分（良好）、5分（优秀）");
        
        return prompt.toString();
    }
    
    /**
     * 获取维度的中文显示名称
     */
    public String getDimensionDisplayName(String dimension) {
        switch (dimension.toLowerCase()) {
            case "ridability":
            case "feasibility": return "可骑行性";
            case "accessibility": return "可达性";
            case "safety": return "安全性";
            case "comfort": return "舒适性";
            case "pleasantness": return "愉悦性";
            default: return dimension;
        }
    }
    
    /**
     * 获取维度的简短描述
     */
    public String getDimensionDescription(String dimension) {
        switch (dimension.toLowerCase()) {
            case "ridability":
            case "feasibility": return "评估道路通行便利性和骑行空间充足度";
            case "accessibility": return "评估周边设施丰富程度和到达便利性";
            case "safety": return "评估交通安全保障和机非分隔设施";
            case "comfort": return "评估建筑围合度和空间舒适感";
            case "pleasantness": return "评估街道绿化和视觉美感";
            default: return "未知维度";
        }
    }
    
    /**
     * 格式化语义分割数据
     */
    private String formatSemanticData(Object semanticData) {
        if (semanticData == null) {
            return "无语义分割数据";
        }
        
        StringBuilder formatted = new StringBuilder();
        
        try {
            if (semanticData instanceof Map) {
                Map<String, Object> data = (Map<String, Object>) semanticData;
                
                // 格式化各个语义分割类别
                formatted.append("道路占比: ").append(formatRatio(data.get("road"))).append(", ");
                formatted.append("建筑占比: ").append(formatRatio(data.get("building"))).append(", ");
                formatted.append("绿化占比: ").append(formatRatio(data.get("vegetation"))).append(", ");
                formatted.append("天空占比: ").append(formatRatio(data.get("sky"))).append(", ");
                formatted.append("人行道占比: ").append(formatRatio(data.get("sidewalk"))).append(", ");
                formatted.append("车辆占比: ").append(formatRatio(data.get("car")));
                
                // 分析绿化程度
                double vegetationRatio = parseDouble(data.get("vegetation"));
                if (vegetationRatio > 0.3) {
                    formatted.append(" [高绿化率]");
                } else if (vegetationRatio > 0.15) {
                    formatted.append(" [中等绿化率]");
                } else {
                    formatted.append(" [低绿化率]");
                }
                
                // 分析建筑围合度
                double buildingRatio = parseDouble(data.get("building"));
                double skyRatio = parseDouble(data.get("sky"));
                if (buildingRatio > 0.4 && skyRatio < 0.3) {
                    formatted.append(" [紧密围合]");
                } else if (buildingRatio > 0.2 && skyRatio < 0.5) {
                    formatted.append(" [适度围合]");
                } else {
                    formatted.append(" [开放空间]");
                }
            } else {
                formatted.append(semanticData.toString());
            }
        } catch (Exception e) {
            formatted.append("数据格式错误");
        }
        
        return formatted.toString();
    }
    
    /**
     * 格式化安全数据
     */
    private String formatSafetyData(Object safetyData) {
        if (safetyData == null) {
            return "无机非分隔数据";
        }
        
        StringBuilder formatted = new StringBuilder();
        
        try {
            if (safetyData instanceof Map) {
                Map<String, Object> data = (Map<String, Object>) safetyData;
                
                // 格式化分隔类型
                String separationType = getString(data.get("separation_type"));
                if (separationType != null) {
                    formatted.append("分隔类型: ").append(separationType);
                    
                    // 根据分隔类型添加安全等级描述
                    switch (separationType.toLowerCase()) {
                        case "绿化带":
                        case "green_belt":
                            formatted.append(" [最高安全等级]");
                            break;
                        case "护栏":
                        case "barrier":
                            formatted.append(" [高安全等级]");
                            break;
                        case "标线":
                        case "marking":
                            formatted.append(" [基础安全等级]");
                            break;
                        case "混合":
                        case "mixed":
                            formatted.append(" [安全风险较高]");
                            break;
                        default:
                            formatted.append(" [未知安全等级]");
                    }
                }
                
                // 添加其他安全相关信息
                String width = getString(data.get("width"));
                if (width != null) {
                    formatted.append(", 宽度: ").append(width);
                }
                
                String quality = getString(data.get("quality"));
                if (quality != null) {
                    formatted.append(", 质量: ").append(quality);
                }
                
            } else {
                formatted.append(safetyData.toString());
            }
        } catch (Exception e) {
            formatted.append("数据格式错误");
        }
        
        return formatted.toString();
    }
    
    /**
     * 格式化比例数据
     */
    private String formatRatio(Object ratio) {
        if (ratio == null) {
            return "0%";
        }
        
        try {
            double value = parseDouble(ratio);
            return String.format("%.1f%%", value * 100);
        } catch (Exception e) {
            return "0%";
        }
    }
    
    /**
     * 解析双精度数值
     */
    private double parseDouble(Object value) {
        if (value == null) {
            return 0.0;
        }
        
        if (value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        
        try {
            return Double.parseDouble(value.toString());
        } catch (NumberFormatException e) {
            return 0.0;
        }
    }
    
    /**
     * 获取字符串值
     */
    private String getString(Object value) {
        if (value == null) {
            return null;
        }
        return value.toString();
    }
}