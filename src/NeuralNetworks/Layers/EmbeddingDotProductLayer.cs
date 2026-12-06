// Neural Networks in C♯
// File name: EmbeddingDotProductLayer.cs
// www.kowaliszyn.pl, 2025 - 2026

using NeuralNetworks.Core;
using NeuralNetworks.Layers.OperationList;
using NeuralNetworks.Operations.Parameterized;
using NeuralNetworks.ParamInitializers;
using NeuralNetworks.Regularization;

namespace NeuralNetworks.Layers;

public class EmbeddingDotProductLayer(int vocabSize, int embeddingDim, ParamInitializer paramInitializer, IRegularizer? regularizer = null)
    : Layer<int[,], float[,]>
{
    private EmbeddingLookupDotProduct? _embeddingLookupDotProduct;

    public override OperationListBuilder<int[,], float[,]> CreateOperationListBuilder()
    {
        // Initialize two embedding matrices: [vocabSize, embeddingDim]
        // We can do it in one shot, but for clarity, we separate input and output embeddings.
        float[,] inputEmbeddings = paramInitializer.InitWeights(vocabSize, embeddingDim);
        float[,] outputEmbeddings = paramInitializer.InitWeights(vocabSize, embeddingDim);
        float[,] embeddings = inputEmbeddings.Concat(outputEmbeddings);

        return AddOperation(_embeddingLookupDotProduct = new EmbeddingLookupDotProduct(embeddings, regularizer));
    }

    /// <summary>
    /// Gets parameters from the EmbeddingLookupDotProduct operation.
    /// </summary>
    /// <returns>Embedding matrix [vocabSize, embeddingDim].</returns>
    public float[,] GetEmbeddings()
    {
        return _embeddingLookupDotProduct?.GetEmbeddings()
            ?? throw new InvalidOperationException("Embedding layer is not initialized.");
    }

    public override string ToString() 
        => $"EmbeddingDotProductLayer(vocabSize={vocabSize}, embeddingDim={embeddingDim}, paramInitializer={paramInitializer}, regularizer={regularizer})";
}
