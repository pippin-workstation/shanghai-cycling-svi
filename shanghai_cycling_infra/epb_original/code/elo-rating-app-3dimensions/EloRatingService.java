package com.example.elo_rating_app.service;

import com.example.elo_rating_app.model.ImageSample;
import com.example.elo_rating_app.model.ComparisonRecord;
import com.example.elo_rating_app.repository.ImageSampleRepository;
import com.example.elo_rating_app.repository.ComparisonRecordRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.*;
import java.util.stream.Collectors;

@Service
@Transactional
public class EloRatingService {

    @Autowired
    private ImageSampleRepository imageRepository;

    @Autowired
    private ComparisonRecordRepository comparisonRepository;

    private static final double K_FACTOR = 60.0; // 修改：从32.0改为60.0，提升分数区分度
    private static final Random random = new Random();

    // 会话级别的已比较图片对缓存（避免短时间内重复）
    private static final Set<String> recentComparedPairs = new HashSet<>();
    private static final int MAX_CACHE_SIZE = 50; // 最大缓存大小

    /**
     * 获取随机的图片对用于比较（智能避重算法）
     */
    public ImagePair getRandomImagePairWithoutDimension() {
        List<ImageSample> allImages = imageRepository.findAll();
        if (allImages.size() < 2) {
            return null;
        }

        // 清理过期的缓存
        if (recentComparedPairs.size() > MAX_CACHE_SIZE) {
            recentComparedPairs.clear();
        }

        // 尝试获取未比较过的图片对
        ImageSample image1 = null;
        ImageSample image2 = null;
        int maxAttempts = 20; // 最大尝试次数
        int attempts = 0;

        while (attempts < maxAttempts) {
            // 智能选择：优先选择比较次数较少的图片
            List<ImageSample> sortedByComparisons = allImages.stream()
                    .sorted(Comparator.comparingInt(ImageSample::getTotalComparisons))
                    .collect(Collectors.toList());

            // 从比较次数较少的图片中随机选择
            int selectRange = Math.min(sortedByComparisons.size(), 10); // 从前10个比较次数较少的图片中选择
            image1 = sortedByComparisons.get(random.nextInt(selectRange));

            // 选择第二张图片，避免与第一张相同
            do {
                image2 = allImages.get(random.nextInt(allImages.size()));
            } while (image1.getId().equals(image2.getId()));

            // 检查是否是最近比较过的图片对
            String pairKey = generatePairKey(image1.getId(), image2.getId());
            if (!recentComparedPairs.contains(pairKey)) {
                // 添加到缓存
                recentComparedPairs.add(pairKey);
                break;
            }

            attempts++;
        }

        // 如果尝试多次都是重复的，就直接返回（避免无限循环）
        if (attempts >= maxAttempts && image1 != null && image2 != null) {
            String pairKey = generatePairKey(image1.getId(), image2.getId());
            recentComparedPairs.add(pairKey);
        }

        return new ImagePair(image1, image2, null);
    }

    /**
     * 获取随机的图片对用于比较（兼容原有单维度模式）
     */
    public ImagePair getRandomImagePair() {
        ImagePair pair = getRandomImagePairWithoutDimension();
        if (pair == null) {
            return null;
        }

        // 随机选择评价维度
        String[] dimensions = {"ridability", "accessibility", "safety", "comfort", "pleasantness"};
        String dimension = dimensions[random.nextInt(dimensions.length)];

        return new ImagePair(pair.getImage1(), pair.getImage2(), dimension);
    }

    /**
     * 生成图片对的唯一键（用于缓存）
     */
    private String generatePairKey(Long id1, Long id2) {
        // 确保顺序一致，避免 (1,2) 和 (2,1) 被认为是不同的对
        Long minId = Math.min(id1, id2);
        Long maxId = Math.max(id1, id2);
        return minId + "-" + maxId;
    }

    /**
     * 获取智能推荐的图片对（基于评价需求）
     * 优先推荐：
     * 1. 评价次数较少的图片
     * 2. ELO分数接近的图片（更有比较意义）
     * 3. 避免最近比较过的图片对
     */
    public ImagePair getRecommendedImagePair() {
        List<ImageSample> allImages = imageRepository.findAll();
        if (allImages.size() < 2) {
            return null;
        }

        // 计算每张图片的综合比较需求度
        List<ImageSample> rankedImages = allImages.stream()
                .sorted((img1, img2) -> {
                    // 计算评价需求度：比较次数越少，需求度越高
                    int score1 = calculateEvaluationNeed(img1);
                    int score2 = calculateEvaluationNeed(img2);
                    return Integer.compare(score1, score2);
                })
                .collect(Collectors.toList());

        // 从需求度较高的图片中选择
        ImageSample image1 = rankedImages.get(0);
        ImageSample image2 = null;

        // 寻找与image1 ELO分数接近的图片
        double targetElo = getAverageElo(image1);
        for (int i = 1; i < rankedImages.size(); i++) {
            ImageSample candidate = rankedImages.get(i);
            double candidateElo = getAverageElo(candidate);

            // 检查ELO差距是否合理（调整为不超过300分，适应新的K值）
            if (Math.abs(targetElo - candidateElo) <= 300) {
                String pairKey = generatePairKey(image1.getId(), candidate.getId());
                if (!recentComparedPairs.contains(pairKey)) {
                    image2 = candidate;
                    recentComparedPairs.add(pairKey);
                    break;
                }
            }
        }

        // 如果找不到合适的，就随机选择
        if (image2 == null) {
            return getRandomImagePairWithoutDimension();
        }

        return new ImagePair(image1, image2, null);
    }

    /**
     * 计算图片的评价需求度（分数越低表示需求度越高）
     */
    private int calculateEvaluationNeed(ImageSample image) {
        // 基础分数：总比较次数
        int baseScore = image.getTotalComparisons() * 8; // 调整权重，加快收敛

        // 各维度比较次数的不均衡惩罚
        int[] dimensionGames = {
                image.getRidabilityGames(),
                image.getAccessibilityGames(),
                image.getSafetyGames(),
                image.getComfortGames(),
                image.getPleasantnessGames()
        };

        int maxGames = Arrays.stream(dimensionGames).max().orElse(0);
        int minGames = Arrays.stream(dimensionGames).min().orElse(0);
        int imbalancePenalty = (maxGames - minGames) * 3; // 减少不均衡惩罚

        return baseScore + imbalancePenalty;
    }

    /**
     * 计算图片的平均ELO分数
     */
    private double getAverageElo(ImageSample image) {
        return (image.getRidabilityElo() + image.getAccessibilityElo() +
                image.getSafetyElo() + image.getComfortElo() +
                image.getPleasantnessElo()) / 5.0;
    }

    /**
     * 更新ELO评分
     */
    public void updateEloRatings(Long winnerId, Long loserId, String dimension, boolean isDraw) {
        ImageSample winner = imageRepository.findById(winnerId)
                .orElseThrow(() -> new RuntimeException("Winner image not found"));
        ImageSample loser = imageRepository.findById(loserId)
                .orElseThrow(() -> new RuntimeException("Loser image not found"));

        double winnerEloBefore = winner.getEloForDimension(dimension);
        double loserEloBefore = loser.getEloForDimension(dimension);

        // 计算期望得分
        double winnerExpected = calculateExpectedScore(winnerEloBefore, loserEloBefore);
        double loserExpected = calculateExpectedScore(loserEloBefore, winnerEloBefore);

        // 计算实际得分
        double winnerActual = isDraw ? 0.5 : 1.0;
        double loserActual = isDraw ? 0.5 : 0.0;

        // 更新ELO评分（使用新的K_FACTOR = 60）
        double newWinnerElo = winnerEloBefore + K_FACTOR * (winnerActual - winnerExpected);
        double newLoserElo = loserEloBefore + K_FACTOR * (loserActual - loserExpected);

        // 保存更新后的评分
        winner.setEloForDimension(dimension, newWinnerElo);
        loser.setEloForDimension(dimension, newLoserElo);

        imageRepository.save(winner);
        imageRepository.save(loser);

        // 记录比较历史
        ComparisonRecord record = new ComparisonRecord(
                winnerId, loserId, dimension, isDraw,
                winnerEloBefore, newWinnerElo,
                loserEloBefore, newLoserElo
        );
        comparisonRepository.save(record);
    }

    /**
     * 批量更新多个维度的ELO评分
     */
    @Transactional
    public void updateBatchEloRatings(Long image1Id, Long image2Id, Map<String, String> evaluationResults) {
        for (Map.Entry<String, String> entry : evaluationResults.entrySet()) {
            String dimension = entry.getKey();
            String result = entry.getValue();

            Long winnerId, loserId;
            boolean isDraw;

            switch (result) {
                case "draw":
                    winnerId = image1Id;
                    loserId = image2Id;
                    isDraw = true;
                    break;
                case "left":
                    winnerId = image1Id;
                    loserId = image2Id;
                    isDraw = false;
                    break;
                case "right":
                    winnerId = image2Id;
                    loserId = image1Id;
                    isDraw = false;
                    break;
                default:
                    throw new IllegalArgumentException("Invalid evaluation result: " + result);
            }

            // 更新单个维度的ELO评分
            updateEloRatings(winnerId, loserId, dimension, isDraw);
        }
    }

    /**
     * 计算期望得分
     */
    private double calculateExpectedScore(double ratingA, double ratingB) {
        return 1.0 / (1.0 + Math.pow(10, (ratingB - ratingA) / 400.0));
    }

    /**
     * 获取指定维度的排名
     */
    public List<ImageSample> getRankingByDimension(String dimension) {
        switch (dimension.toLowerCase()) {
            case "ridability":
                return imageRepository.findAllOrderByRidabilityEloDesc();
            case "accessibility":
                return imageRepository.findAllOrderByAccessibilityEloDesc();
            case "safety":
                return imageRepository.findAllOrderBySafetyEloDesc();
            case "comfort":
                return imageRepository.findAllOrderByComfortEloDesc();
            case "pleasantness":
                return imageRepository.findAllOrderByPleasantnessEloDesc();
            default:
                throw new IllegalArgumentException("Unknown dimension: " + dimension);
        }
    }

    /**
     * 清理缓存（用于重置时）
     */
    public void clearCache() {
        recentComparedPairs.clear();
    }

    /**
     * 内部类：图片对
     */
    public static class ImagePair {
        private final ImageSample image1;
        private final ImageSample image2;
        private final String dimension; // 可以为null，表示批量评价模式

        public ImagePair(ImageSample image1, ImageSample image2, String dimension) {
            this.image1 = image1;
            this.image2 = image2;
            this.dimension = dimension;
        }

        public ImageSample getImage1() { return image1; }
        public ImageSample getImage2() { return image2; }
        public String getDimension() { return dimension; }

        public String getDimensionDisplayName() {
            if (dimension == null) {
                return "批量评价"; // 批量评价模式
            }

            switch (dimension.toLowerCase()) {
                case "ridability": return "可骑行性";
                case "accessibility": return "可达性";
                case "safety": return "安全性";
                case "comfort": return "舒适性建筑围合度"; // 修改舒适度描述
                case "pleasantness": return "愉悦性";
                default: return dimension;
            }
        }

        public boolean isBatchMode() {
            return dimension == null;
        }
    }
}