// Neural Networks in C♯
// File name: EmbeddingLookupDotProduct.cs
// www.kowaliszyn.pl, 2025 - 2026

using System.Diagnostics;

using NeuralNetworks.Losses;
using NeuralNetworks.Regularization;

namespace NeuralNetworks.Operations.Parameterized;

/// <summary>
/// Embedding lookup followed by dot product operation for a neural network.
/// </summary>
/// <remarks>
/// The input is int[batchSize, 2], where the first column contains input (central) token indices and the second column
/// contains output (context) token indices. The operation looks up the corresponding embedding vectors for the input
/// and output tokens, and computes their dot product for each batch item.
/// </remarks>
/// <param name="embeddings">
/// Input embeddings and output embeddings concatenated vertically [2 * vocabSize, embeddingDim]
/// </param>
/// <param name="regularizer"></param>
public class EmbeddingLookupDotProduct(float[,] embeddings, IRegularizer? regularizer = null)
    : ParamOperation<int[,], float[,], float[,]>(embeddings, regularizer)
{
    private int _batchSize;
    private int _sequenceLength;

    /// <summary>
    /// Calculates a dot-product output for each input batch item.
    /// </summary>
    /// <remarks>
    /// The input sequence length must be at least 2.
    /// </remarks>
    /// <param name="inference">true if calculating output for inference; otherwise, false.</param>
    /// <returns>
    /// A two-dimensional array containing one output value per input batch item. The output values are the logits
    /// intended to serve as the input to <see cref="SigmoidBinaryCrossEntropyLoss"/>.
    /// </returns>
    protected override float[,] CalcOutput(bool inference)
    {
        _batchSize = Input.GetLength(0);
        _sequenceLength = Input.GetLength(1);

        Debug.Assert(_sequenceLength >= 2, "Sequence length must be at least 2 for dot product operation.");

        int embeddingDim = Param.GetLength(1);
        int vocabSize = Param.GetLength(0) / 2;

        float[,] output = new float[_batchSize, 1];

        for (int b = 0; b < _batchSize; b++)
        {
            int inputTokenId = Input[b, 0];
            int outputTokenId = Input[b, 1];

            Debug.Assert(inputTokenId >= 0 && inputTokenId < vocabSize, $"Input token index out of range: {inputTokenId}");
            Debug.Assert(outputTokenId >= 0 && outputTokenId < vocabSize, $"Output token index out of range: {outputTokenId}");

            float dotProduct = 0f;
            for (int e = 0; e < embeddingDim; e++)
            {
                dotProduct += Param[inputTokenId, e] * Param[vocabSize + outputTokenId, e];
            }
            output[b, 0] = dotProduct;
        }

        // The output logits, which are intended to serve as the input to SigmoidBinaryCrossEntropyLoss
        return output;
    }

    protected override float[,] CalcParamGradient(float[,] outputGradient)
    {
        int paramLength = Param.GetLength(0);
        int embeddingDim = Param.GetLength(1);
        int vocabSize = paramLength / 2;

        float[,] paramGradient = new float[paramLength, embeddingDim];

        for (int b = 0; b < _batchSize; b++)
        {
            int inputTokenId = Input[b, 0];
            int outputTokenId = Input[b, 1];

            float grad = outputGradient[b, 0];

            for (int e = 0; e < embeddingDim; e++)
            {
                // Gradients for input embeddings
                paramGradient[inputTokenId, e] += grad * Param[vocabSize + outputTokenId, e];

                // Gradients for output embeddings
                paramGradient[vocabSize + outputTokenId, e] += grad * Param[inputTokenId, e];
            }
        }
        return paramGradient;
    }

    /// <summary>
    /// Calculates the gradient of the input indices based on the output gradient.
    /// </summary>
    /// <param name="outputGradient"></param>
    /// <returns>
    /// Input gradient (not used for integer indices, returns zero array).
    /// </returns>
    protected override int[,] CalcInputGradient(float[,] outputGradient)
        // Return dummy gradient for integer input (not used in backprop)
        => new int[_batchSize, _sequenceLength];

    /// <summary>
    /// Gets the input embeddings (the upper half of operation's params), adds the output embeddings (the lower half of
    /// operation's params), and divides by 2 to get the average embeddings.
    /// </summary>
    /// <returns>
    /// A two-dimensional array of embeddings, or `null`.
    /// </returns>
    internal float[,]? GetEmbeddings()
    {
        if (Param == null)
            return null;

        int vocabSize = Param.GetLength(0) / 2;
        int embeddingDim = Param.GetLength(1);

        float[,] embeddings = new float[vocabSize, embeddingDim];
        
        for (int i = 0; i < vocabSize; i++)
        {
            for (int j = 0; j < embeddingDim; j++)
            {
                embeddings[i, j] = (Param[i, j] + Param[vocabSize + i, j]) / 2;
                //embeddings[i, j] = Param[i, j];
            }
        }
        return embeddings;
    }
}
