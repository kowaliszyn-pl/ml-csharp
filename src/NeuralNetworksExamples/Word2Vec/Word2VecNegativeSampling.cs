// Neural Networks in C♯
// File name: Word2VecNegativeSampling.cs
// www.kowaliszyn.pl, 2025 - 2026

using System.Diagnostics;

using Microsoft.Extensions.Logging;

using NeuralNetworks.Core;
using NeuralNetworks.DataSources;
using NeuralNetworks.Layers;
using NeuralNetworks.LearningRates;
using NeuralNetworks.Losses;
using NeuralNetworks.Models;
using NeuralNetworks.Models.LayerList;
using NeuralNetworks.Operations.ActivationFunctions;
using NeuralNetworks.Optimizers;
using NeuralNetworks.ParamInitializers;
using NeuralNetworks.Trainers;
using NeuralNetworks.Trainers.Logging;

using static System.Console;
using static NeuralNetworksExamples.Word2Vec.Utils;

namespace NeuralNetworksExamples.Word2Vec;

/// <summary>
/// Represents a Word2Vec model that learns token embeddings using negative sampling with a sigmoid binary cross-entropy
/// objective.
/// </summary>
/// <remarks>
/// Builds an embedding layer followed by a single-unit linear output layer for binary classification of target-context
/// pairs. The shape of input data is int[batchSize, 2], where the first column contains center word indices and the
/// second column contains context word indices.
/// </remarks>
/// <param name="vocabSize">Number of tokens in the vocabulary used to create the embedding table.</param>
/// <param name="embeddingDim">Number of features in each embedding vector.</param>
/// <param name="random">
/// Random number generator used for parameter initialization and stochastic behavior; if null, a default generator is
/// used.
/// </param>
internal class Word2VecNegativeSamplingModel(int vocabSize, int embeddingDim, SeededRandom? random = null)
    : BaseModel<int[,], float[,]>(new SigmoidBinaryCrossEntropyLoss(), random)
{
    private EmbeddingDotProductLayer? _embeddingDotProductLayer;

    protected override LayerListBuilder<int[,], float[,]> CreateLayerListBuilder()
    {
        GlorotInitializer initializer = new(Random);
        _embeddingDotProductLayer = new EmbeddingDotProductLayer(vocabSize, embeddingDim, initializer);

        return AddLayer(_embeddingDotProductLayer);
            //.AddLayer(new DenseLayer(1, new Linear(), initializer));
    }

    public float[,] GetEmbeddings()
    {
        Debug.Assert(_embeddingDotProductLayer != null, "_embeddingDotProductLayer should not be null here.");
        return _embeddingDotProductLayer.GetEmbeddings();
    }
}

internal class Word2VecNegativeSampling
{
    private const int RandomSeed = 261205;
    private const int Epochs = 1200; // 2000;
    private const int BatchSize = 16;
    private const int EvalEveryEpochs = 200;
    private const int LogEveryEpochs = 100;
    private const int EmbeddingDim = 7;
    private const int WindowSize = 3; // Context window size
    private const string DataFileName = "data1.txt";
    private const int K = 20;

    private const float InitialLearningRate = 0.09f;
    private const float FinalLearningRate = 0.01f;

    public static void Run()
    {
        ILogger logger = Program.LoggerFactory.CreateLogger<Word2VecNegativeSampling>();

        WriteLine("Load and preprocess the corpus...");

        Dictionary<string, int> wordToTokenId;
        List<string> tokenIdToWord;
        string[][] words;

        (wordToTokenId, tokenIdToWord, words) = LoadAndPreprocessCorpus(DataFileName);

        int vocabSize = tokenIdToWord.Count;

        // Generate training pairs (center word, context word) using Skip-gram
        // p is 1, if the context word is a positive sample, and 0 if it is a negative sample
        List<(int center, int context, int p)> trainingPairs = [];

        Random random = new(RandomSeed);

        foreach (string[] sentence in words)
        {
            int[] tokenIdsInSentence = [.. sentence.Select(w => wordToTokenId[w])];
            int sentenceLength = tokenIdsInSentence.Length;

            for (int i = 0; i < sentenceLength; i++)
            {
                int centerWordId = tokenIdsInSentence[i];

                // Determine the context window boundaries
                int firstWordIndex = Math.Max(0, i - WindowSize);
                int lastWordIndex = Math.Min(sentenceLength - 1, i + WindowSize);

                // Add positive samples (context words)
                for (int j = firstWordIndex; j <= lastWordIndex; j++)
                {
                    if (j != i) // Exclude the center word itself
                    {
                        int contextWordId = tokenIdsInSentence[j];
                        trainingPairs.Add((centerWordId, contextWordId, 1)); // Positive sample
                    }
                }

                // Add negative samples (random words from the vocabulary)

                HashSet<int> positiveContextIds = [..trainingPairs
                    .Where(tp => tp.center == centerWordId && tp.p == 1)
                    .Select(tp => tp.context)
                ];

                for (int k = 0; k < K; k++)
                {
                    int negativeSampleId;
                    do
                    {
                        negativeSampleId = random.Next(vocabSize);
                    }
                    while (negativeSampleId == centerWordId || positiveContextIds.Contains(negativeSampleId));

                    trainingPairs.Add((centerWordId, negativeSampleId, 0)); // Negative sample
                }
            }
        }

        // Prepare training data
        int numSamples = trainingPairs.Count;
        int[,] xTrain = new int[numSamples, 2]; // Center words and context words
        float[,] yTrain = new float[numSamples, 1]; // Labels (1 for positive, 0 for negative)

        for (int i = 0; i < numSamples; i++)
        {
            xTrain[i, 0] = trainingPairs[i].center;
            xTrain[i, 1] = trainingPairs[i].context;
            yTrain[i, 0] = trainingPairs[i].p;
        }

        // Create xTest and yTest
        int validationSize = Math.Min(20, numSamples);
        int[,] xTest = new int[validationSize, 2];
        float[,] yTest = new float[validationSize, 1];

        for (int i = 0; i < validationSize; i++)
        {
            xTest[i, 0] = xTrain[i, 0];
            xTest[i, 1] = xTrain[i, 1];
            yTest[i, 0] = yTrain[i, 0];
        }

        WriteLine($"\nVocabulary size: {vocabSize}");
        WriteLine($"Words: {string.Join(", ", tokenIdToWord.Order())}");
        WriteLine();
        WriteLine($"Training pairs generated: {trainingPairs.Count}");
        WriteLine($"First 15 training pairs: {string.Join(", ", trainingPairs
            .Take(15)
            .Select(p => $"({tokenIdToWord[p.center]}, {tokenIdToWord[p.context]}, {p.p})"))}");
        WriteLine();

        // Create simple data source (using a small subset for validation)

        SimpleDataSource<int[,], float[,]> dataSource = new(xTrain, yTrain, xTest, yTest);

        SeededRandom commonRandom = new(RandomSeed);

        // Create Word2Vec model
        Word2VecNegativeSamplingModel model = new(vocabSize, EmbeddingDim, commonRandom);

        // Create optimizer with learning rate schedule
        ExponentialDecayLearningRate learningRateSchedule = new(InitialLearningRate, FinalLearningRate);
        AdamOptimizer optimizer = new(learningRateSchedule);

        // Create trainer
        Trainer<int[,], float[,]> trainer = new(
            model,
            optimizer,
            ConsoleOutputMode.OnlyOnEval,
            commonRandom,
            logger
        )
        {
            Memo = $"K={K}"
        };

        WriteLine("🚀 Training Word2Vec model...");

        // Train the model
        float? finalLoss = trainer.Fit(
            dataSource,
            epochs: Epochs,
            evalEveryEpochs: EvalEveryEpochs,
            logEveryEpochs: LogEveryEpochs,
            batchSize: BatchSize,
            restart: true,
            displayDescriptionOnStart: true
        );

        float[,] learnedEmbeddings = model.GetEmbeddings();

        // Display 10 first words with their embeddings
        DisplayWordEmbeddings(learnedEmbeddings, tokenIdToWord, 10);

        // Demonstrate word similarity
        DisplayWordSimilarity(learnedEmbeddings, tokenIdToWord, wordToTokenId);

        // Apply dimensionality reduction (PCA) and save the visualization to PNG
        SavePcaReductionChart(learnedEmbeddings, tokenIdToWord);

        // Apply dimensionality reduction (t-SNE) and save the visualization to PNG
        SaveTsneReductionChart(learnedEmbeddings, tokenIdToWord, RandomSeed);

        string modelPath = $"word2vec_negative_final_{EmbeddingDim}.json";
        model.SaveParams(modelPath, $"Final trained model with loss {finalLoss:F5}.");
        ForegroundColor = ConsoleColor.Green;
        WriteLine($"\nModel parameters saved to {modelPath}.");
        ResetColor();
    }


}
