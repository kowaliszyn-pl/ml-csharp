// Neural Networks in C♯
// File name: Word2VecNegativeSampling.cs
// www.kowaliszyn.pl, 2025 - 2026

using System.Diagnostics;

using NeuralNetworks.Core;
using NeuralNetworks.Layers;
using NeuralNetworks.Losses;
using NeuralNetworks.Models;
using NeuralNetworks.Models.LayerList;
using NeuralNetworks.Operations.ActivationFunctions;
using NeuralNetworks.ParamInitializers;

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
    private EmbeddingDotProductLayer? _embeddingLayer;

    protected override LayerListBuilder<int[,], float[,]> CreateLayerListBuilder()
    {
        GlorotInitializer initializer = new(Random);
        return
            AddLayer(_embeddingLayer = new EmbeddingDotProductLayer(vocabSize, embeddingDim, initializer))
            .AddLayer(new DenseLayer(1, new Linear(), initializer));
    }

    public float[,] GetEmbeddings()
    {
        Debug.Assert(_embeddingLayer != null, "_embeddingLayer should not be null here.");
        return _embeddingLayer.GetEmbeddings();
    }
}

internal static class Word2VecNegativeSampling
{
    public static void Run()
    {
    }
}
