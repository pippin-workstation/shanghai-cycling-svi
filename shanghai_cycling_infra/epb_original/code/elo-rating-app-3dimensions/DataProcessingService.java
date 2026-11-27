package com.example.elo_rating_app.service;

import com.example.elo_rating_app.model.ImageSample;
import com.example.elo_rating_app.model.StreetSemanticData;
import com.example.elo_rating_app.model.StreetSeparationData;
import com.example.elo_rating_app.repository.ImageSampleRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

@Service
public class DataProcessingService {

    @Autowired
    private ImageSampleRepository imageRepository;
    
    private static final double COORDINATE_TOLERANCE = 0.001; // 坐标匹配容差
    private static final Pattern COORDINATE_PATTERN = Pattern.compile("([\\d.]+)_([\\d.]+)");
    
    /**
     * 从CSV文件加载语义分析数据
     */
    public List<StreetSemanticData> loadSemanticData(String csvFilePath) throws IOException {
        List<StreetSemanticData> semanticDataList = new ArrayList<>();
        
        try (BufferedReader reader = new BufferedReader(new FileReader(csvFilePath))) {
            String line;
            String[] headers = null;
            
            while ((line = reader.readLine()) != null) {
                if (headers == null) {
                    headers = line.split(",");
                    continue;
                }
                
                String[] values = line.split(",");
                if (values.length != headers.length) {
                    continue; // 跳过格式不正确的行
                }
                
                StreetSemanticData data = parseSemanticData(headers, values);
                if (data != null) {
                    semanticDataList.add(data);
                }
            }
        }
        
        return semanticDataList;
    }
    
    /**
     * 解析语义分析数据行
     */
    private StreetSemanticData parseSemanticData(String[] headers, String[] values) {
        try {
            StreetSemanticData data = new StreetSemanticData();
            
            for (int i = 0; i < headers.length; i++) {
                String header = headers[i].trim().toLowerCase();
                String value = values[i].trim();
                
                if (value.isEmpty()) continue;
                
                switch (header) {
                    case "longitude":
                        data.setLongitude(Double.parseDouble(value));
                        break;
                    case "latitude":
                        data.setLatitude(Double.parseDouble(value));
                        break;
                    case "building":
                        data.setBuildingRatio(Double.parseDouble(value));
                        break;
                    case "road":
                        data.setRoadRatio(Double.parseDouble(value));
                        break;
                    case "sidewalk":
                        data.setSidewalkRatio(Double.parseDouble(value));
                        break;
                    case "green":
                        data.setGreenRatio(Double.parseDouble(value));
                        break;
                    case "sky":
                        data.setSkyRatio(Double.parseDouble(value));
                        break;
                    case "car":
                        data.setCarRatio(Double.parseDouble(value));
                        break;
                    case "person":
                        data.setPersonRatio(Double.parseDouble(value));
                        break;
                    case "fence":
                        data.setFenceRatio(Double.parseDouble(value));
                        break;
                    case "other":
                        data.setOtherRatio(Double.parseDouble(value));
                        break;
                }
            }
            
            // 验证必要字段
            if (data.getLongitude() == null || data.getLatitude() == null) {
                return null;
            }
            
            // 处理缺失值
            handleMissingValues(data);
            
            // 计算派生指标
            data.calculateEnclosureLevel();
            data.calculateGreenQualityScore();
            data.calculateSpatialOpenness();
            
            return data;
            
        } catch (NumberFormatException e) {
            return null; // 跳过格式错误的数据
        }
    }
    
    /**
     * 从CSV文件加载机非分隔数据
     */
    public List<StreetSeparationData> loadSeparationData(String csvFilePath) throws IOException {
        List<StreetSeparationData> separationDataList = new ArrayList<>();
        
        try (BufferedReader reader = new BufferedReader(new FileReader(csvFilePath))) {
            String line;
            String[] headers = null;
            
            while ((line = reader.readLine()) != null) {
                if (headers == null) {
                    headers = line.split(",");
                    continue;
                }
                
                String[] values = line.split(",");
                if (values.length != headers.length) {
                    continue; // 跳过格式不正确的行
                }
                
                StreetSeparationData data = parseSeparationData(headers, values);
                if (data != null) {
                    separationDataList.add(data);
                }
            }
        }
        
        return separationDataList;
    }
    
    /**
     * 解析机非分隔数据行
     */
    private StreetSeparationData parseSeparationData(String[] headers, String[] values) {
        try {
            StreetSeparationData data = new StreetSeparationData();
            
            for (int i = 0; i < headers.length; i++) {
                String header = headers[i].trim().toLowerCase();
                String value = values[i].trim();
                
                if (value.isEmpty()) continue;
                
                switch (header) {
                    case "longitude":
                        data.setLongitude(Double.parseDouble(value));
                        break;
                    case "latitude":
                        data.setLatitude(Double.parseDouble(value));
                        break;
                    case "separation_type":
                        data.setSeparationType(value);
                        break;
                    case "separation_quality":
                        data.setSeparationQuality(value);
                        break;
                    case "traffic_volume":
                        data.setTrafficVolume(value);
                        break;
                    case "lane_width":
                        data.setLaneWidth(Double.parseDouble(value));
                        break;
                    case "road_condition":
                        data.setRoadCondition(value);
                        break;
                    case "safety_level":
                        data.setSafetyLevel(Integer.parseInt(value));
                        break;
                }
            }
            
            // 验证必要字段
            if (data.getLongitude() == null || data.getLatitude() == null) {
                return null;
            }
            
            // 处理缺失值
            handleMissingValues(data);
            
            // 计算安全指标
            data.calculateSafetyMetrics();
            
            return data;
            
        } catch (NumberFormatException e) {
            return null; // 跳过格式错误的数据
        }
    }
    
    /**
     * 根据坐标匹配图像数据与语义分析数据
     */
    public StreetSemanticData findSemanticDataByCoordinate(double longitude, double latitude, 
                                                           List<StreetSemanticData> semanticDataList) {
        return semanticDataList.stream()
            .filter(data -> isCoordinateMatch(longitude, latitude, data.getLongitude(), data.getLatitude()))
            .findFirst()
            .orElse(null);
    }
    
    /**
     * 根据坐标匹配图像数据与机非分隔数据
     */
    public StreetSeparationData findSeparationDataByCoordinate(double longitude, double latitude, 
                                                               List<StreetSeparationData> separationDataList) {
        return separationDataList.stream()
            .filter(data -> isCoordinateMatch(longitude, latitude, data.getLongitude(), data.getLatitude()))
            .findFirst()
            .orElse(null);
    }
    
    /**
     * 从图像文件名提取坐标信息
     */
    public double[] extractCoordinatesFromFilename(String filename) {
        Matcher matcher = COORDINATE_PATTERN.matcher(filename);
        if (matcher.find()) {
            try {
                double longitude = Double.parseDouble(matcher.group(1));
                double latitude = Double.parseDouble(matcher.group(2));
                return new double[]{longitude, latitude};
            } catch (NumberFormatException e) {
                return null;
            }
        }
        return null;
    }
    
    /**
     * 为图像数据耦合外部数据
     */
    public Map<String, Object> coupleDataForImage(ImageSample image, 
                                                  List<StreetSemanticData> semanticDataList, 
                                                  List<StreetSeparationData> separationDataList) {
        Map<String, Object> coupledData = new HashMap<>();
        
        // 从文件名提取坐标
        double[] coordinates = extractCoordinatesFromFilename(image.getFilename());
        if (coordinates == null) {
            return coupledData;
        }
        
        double longitude = coordinates[0];
        double latitude = coordinates[1];
        
        // 匹配语义分析数据
        StreetSemanticData semanticData = findSemanticDataByCoordinate(longitude, latitude, semanticDataList);
        if (semanticData != null) {
            coupledData.put("semantic", semanticData);
        }
        
        // 匹配机非分隔数据
        StreetSeparationData separationData = findSeparationDataByCoordinate(longitude, latitude, separationDataList);
        if (separationData != null) {
            coupledData.put("separation", separationData);
        }
        
        coupledData.put("coordinates", coordinates);
        
        return coupledData;
    }
    
    /**
     * 标准化处理数据，准备输入到AI模型
     */
    public Map<String, Object> standardizeForAI(Map<String, Object> coupledData) {
        Map<String, Object> standardizedData = new HashMap<>();
        
        // 处理语义分析数据
        StreetSemanticData semanticData = (StreetSemanticData) coupledData.get("semantic");
        if (semanticData != null) {
            Map<String, Object> semanticAnalysis = new HashMap<>();
            
            // 建筑围合度分析
            semanticAnalysis.put("enclosure", Map.of(
                "level", semanticData.getEnclosureLevel(),
                "description", semanticData.getEnclosureDescription(),
                "buildingRatio", semanticData.getBuildingRatio()
            ));
            
            // 绿化质量分析
            semanticAnalysis.put("greenery", Map.of(
                "score", semanticData.getGreenQualityScore(),
                "ratio", semanticData.getGreenRatio(),
                "description", getGreeneryDescription(semanticData.getGreenRatio())
            ));
            
            // 空间开阔度分析
            semanticAnalysis.put("openness", Map.of(
                "score", semanticData.getSpatialOpenness(),
                "skyRatio", semanticData.getSkyRatio(),
                "description", getOpennessDescription(semanticData.getSpatialOpenness())
            ));
            
            // 道路基础设施分析
            semanticAnalysis.put("infrastructure", Map.of(
                "roadRatio", semanticData.getRoadRatio(),
                "sidewalkRatio", semanticData.getSidewalkRatio(),
                "description", getInfrastructureDescription(semanticData.getRoadRatio(), semanticData.getSidewalkRatio())
            ));
            
            standardizedData.put("semantic", semanticAnalysis);
        }
        
        // 处理机非分隔数据
        StreetSeparationData separationData = (StreetSeparationData) coupledData.get("separation");
        if (separationData != null) {
            Map<String, Object> safetyAnalysis = new HashMap<>();
            
            safetyAnalysis.put("separationType", separationData.getSeparationType());
            safetyAnalysis.put("safetyLevel", separationData.getSafetyLevel());
            safetyAnalysis.put("safetyScore", separationData.getSafetyScore());
            safetyAnalysis.put("description", separationData.getSafetyDescription());
            safetyAnalysis.put("normalizedScore", separationData.getNormalizedSafetyScore());
            safetyAnalysis.put("suitableForCycling", separationData.isSuitableForCycling());
            
            standardizedData.put("safety", safetyAnalysis);
        }
        
        // 添加坐标信息
        standardizedData.put("coordinates", coupledData.get("coordinates"));
        
        return standardizedData;
    }
    
    /**
     * 坐标匹配判断
     */
    private boolean isCoordinateMatch(double lon1, double lat1, double lon2, double lat2) {
        return Math.abs(lon1 - lon2) <= COORDINATE_TOLERANCE && 
               Math.abs(lat1 - lat2) <= COORDINATE_TOLERANCE;
    }
    
    /**
     * 处理语义分析数据的缺失值
     */
    private void handleMissingValues(StreetSemanticData data) {
        if (data.getBuildingRatio() == null) data.setBuildingRatio(0.0);
        if (data.getRoadRatio() == null) data.setRoadRatio(0.0);
        if (data.getSidewalkRatio() == null) data.setSidewalkRatio(0.0);
        if (data.getGreenRatio() == null) data.setGreenRatio(0.0);
        if (data.getSkyRatio() == null) data.setSkyRatio(0.0);
        if (data.getCarRatio() == null) data.setCarRatio(0.0);
        if (data.getPersonRatio() == null) data.setPersonRatio(0.0);
        if (data.getFenceRatio() == null) data.setFenceRatio(0.0);
        if (data.getOtherRatio() == null) data.setOtherRatio(0.0);
    }
    
    /**
     * 处理机非分隔数据的缺失值
     */
    private void handleMissingValues(StreetSeparationData data) {
        if (data.getSeparationType() == null) data.setSeparationType("mixed_traffic");
        if (data.getSeparationQuality() == null) data.setSeparationQuality("poor");
        if (data.getTrafficVolume() == null) data.setTrafficVolume("medium");
        if (data.getLaneWidth() == null) data.setLaneWidth(3.5);
        if (data.getRoadCondition() == null) data.setRoadCondition("fair");
        if (data.getSafetyLevel() == null) data.setSafetyLevel(1);
    }
    
    /**
     * 获取绿化描述
     */
    private String getGreeneryDescription(Double greenRatio) {
        if (greenRatio == null) return "无绿化信息";
        if (greenRatio > 0.25) return "绿化丰富，环境优美";
        if (greenRatio > 0.15) return "绿化良好，环境舒适";
        if (greenRatio > 0.10) return "绿化一般，有待改善";
        if (greenRatio > 0.05) return "绿化较少，环境单调";
        return "绿化很少，环境较差";
    }
    
    /**
     * 获取开阔度描述
     */
    private String getOpennessDescription(Double openness) {
        if (openness == null) return "空间信息缺失";
        if (openness > 0.4) return "空间非常开阔";
        if (openness > 0.2) return "空间较为开阔";
        if (openness > 0.0) return "空间适中";
        return "空间较为封闭";
    }
    
    /**
     * 获取基础设施描述
     */
    private String getInfrastructureDescription(Double roadRatio, Double sidewalkRatio) {
        if (roadRatio == null || sidewalkRatio == null) return "基础设施信息缺失";
        
        if (sidewalkRatio > 0.15 && roadRatio > 0.2) {
            return "道路和人行道设施完善";
        } else if (sidewalkRatio > 0.10) {
            return "人行道设施较好";
        } else if (roadRatio > 0.25) {
            return "道路设施较好，但人行道不足";
        } else {
            return "基础设施需要改善";
        }
    }
}