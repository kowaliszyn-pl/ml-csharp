// Neural Networks in C♯
// File name: Word2Vec.cs
// www.kowaliszyn.pl, 2025 - 2026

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

using Spectre.Console;

using static System.Console;
using static NeuralNetworksExamples.Word2Vec.Utils;

namespace NeuralNetworksExamples.Word2Vec;

/// <summary>
/// Word2Vec model using Skip-gram architecture. Maps center words to context words.
/// </summary>
/// <remarks>
/// The shape of input data is int[batchSize, 1].
/// </remarks>
internal class Word2VecSoftmaxModel(int vocabSize, int embeddingDim, SeededRandom? random = null)
    : BaseModel<int[,], float[,]>(new LogSoftmaxCrossEntropyLoss(), random)
{
    private EmbeddingLayer? _embeddingLayer;

    protected override LayerListBuilder<int[,], float[,]> CreateLayerListBuilder()
    {
        GlorotInitializer initializer = new(Random);
        return
            AddLayer(_embeddingLayer = new EmbeddingLayer(vocabSize, embeddingDim, initializer))
            .AddLayer(new DenseLayer(vocabSize, new Linear(), initializer));
    }

    /// <summary>
    /// Gets the embeddings for the last batch.
    /// </summary>
    /// <returns>Embedding matrix [batchSize, embeddingDim].</returns>
    public float[,] GetEmbeddingOutput()
    {
        // The embeddings are stored in the first layer (EmbeddingLayer)
        return _embeddingLayer?.Output
            ?? throw new InvalidOperationException("Embedding layer output is not available. Ensure the model has been trained or the embedding layer has been initialized.");
    }

    /// <returns>Embedding matrix [vocabSize, embeddingDim].</returns>
    public float[,] GetEmbeddings()
    {
        // The embeddings are stored in the first layer (EmbeddingLayer)
        return _embeddingLayer?.GetEmbeddings()
            ?? throw new InvalidOperationException("Embedding layer is not initialized.");
    }
}

internal class Word2VecSoftmax
{
    private const int RandomSeed = 260720;
    private const int Epochs = 1000; // 2000;
    private const int BatchSize = 16;
    private const int EvalEveryEpochs = 200;
    private const int LogEveryEpochs = 100;
    private const int EmbeddingDim = 7;
    private const int WindowSize = 3; // Context window size
    private const string DataFileName = "data1.txt";

    private const float InitialLearningRate = 0.1f;
    private const float FinalLearningRate = 0.01f;

    public static void Run()
    {
        ILogger logger = Program.LoggerFactory.CreateLogger<Word2VecSoftmax>();

        WriteLine("Load and preprocess the corpus...");

        // Sample corpus for demonstration
        string[] corpus = [.. File.ReadAllLines(Path.Combine(Program.Word2VecDataFolderPath, DataFileName))
            .Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => line.Trim().ToLower())];

        // Build vocabulary
        Dictionary<string, int> wordToTokenId = [];
        List<string> tokenIdToWord = [];

        // Remove 'the', 'a', 'and', 'in', 'on', 'to', 'is', 'are', 'has', 'have', 'of', 'for', 'with' and so on from the corpus
        HashSet<string> excludedWords = ["the", "a", "an", "and", "in", "on", "to", "is", "are", "has", "have", "of", "for", "with", "s", "be", "was"];
        char[] separators = [' ', '.', ',', '!', '?', ';', ':', '"', '\'', '(', ')', '[', ']', '{', '}', '<', '>', '/', '\\', '|', '-', '_', '+', '=', '*', '&', '^', '%', '$', '#', '@', '!', '~', '`', '\''];

        string[][] words = new string[corpus.Length][];

        for (int i = 0; i < corpus.Length; i++)
        {
            words[i] = [.. corpus[i]
                .Split(separators, StringSplitOptions.RemoveEmptyEntries)
                .Where(word => !excludedWords.Contains(word))];
        }

        foreach (string[] sentence in words)
        {
            foreach (string word in sentence)
            {
                if (!wordToTokenId.ContainsKey(word))
                {
                    wordToTokenId[word] = tokenIdToWord.Count;
                    tokenIdToWord.Add(word);
                }
            }
        }

        int vocabSize = tokenIdToWord.Count;

        // Generate training pairs (center word, context word) using Skip-gram
        List<(int center, int context)> trainingPairs = [];

        foreach (string[] sentence in words)
        {
            int[] tokenIdsInSentence = [.. sentence.Select(w => wordToTokenId[w])];
            int sentenceLength = tokenIdsInSentence.Length;

            for (int i = 0; i < sentenceLength; i++)
            {
                int centerWord = tokenIdsInSentence[i];
                int firstWord = Math.Max(0, i - WindowSize);
                int lastWord = Math.Min(sentenceLength - 1, i + WindowSize);

                // Get context words within window
                for (int j = firstWord; j <= lastWord; j++)
                {
                    if (i != j)
                    {
                        trainingPairs.Add((centerWord, tokenIdsInSentence[j]));
                    }
                }
            }
        }

        // Prepare training data
        int numSamples = trainingPairs.Count;
        int[,] xTrain = new int[numSamples, 1]; // Center words
        float[,] yTrain = new float[numSamples, vocabSize]; // One-hot encoded context words

        for (int i = 0; i < numSamples; i++)
        {
            xTrain[i, 0] = trainingPairs[i].center;
            yTrain[i, trainingPairs[i].context] = 1.0f;
        }

        // Create xTest and yTest
        int validationSize = Math.Min(20, numSamples);
        int[,] xTest = new int[validationSize, 1];
        float[,] yTest = new float[validationSize, vocabSize];

        for (int i = 0; i < validationSize; i++)
        {
            xTest[i, 0] = xTrain[i, 0];
            for (int j = 0; j < vocabSize; j++)
            {
                yTest[i, j] = yTrain[i, j];
            }
        }

        WriteLine($"\nVocabulary size: {vocabSize}");
        WriteLine($"Words: {string.Join(", ", tokenIdToWord.Order())}");
        WriteLine();
        WriteLine($"Training pairs generated: {trainingPairs.Count}");
        WriteLine($"First 15 training pairs: {string.Join(", ", trainingPairs.Take(15).Select(p => $"({tokenIdToWord[p.center]}, {tokenIdToWord[p.context]})"))}");
        WriteLine();

        // Create simple data source (using a small subset for validation)

        SimpleDataSource<int[,], float[,]> dataSource = new(xTrain, yTrain, xTest, yTest);

        SeededRandom commonRandom = new(RandomSeed);

        // Create Word2Vec model
        Word2VecSoftmaxModel model = new(vocabSize, EmbeddingDim, commonRandom);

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
        );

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

        string modelPath = $"word2vec_model_final_{EmbeddingDim}.json";
        model.SaveParams(modelPath, $"Final trained model with loss {finalLoss:F5}.");
        ForegroundColor = ConsoleColor.Green;
        WriteLine($"\nModel parameters saved to {modelPath}.");
        ResetColor();
    }
}
