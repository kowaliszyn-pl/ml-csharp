// Neural Networks in C♯
// File name: OperationsArray.cs
// www.kowaliszyn.pl, 2025 - 2026

using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace NeuralNetworks.Core.Operations;

/// <summary>
/// Provides the baseline array-based CPU implementation of <see cref="IOperations"/> for deterministic reference
/// execution.
/// </summary>
/// <remarks>
/// All kernels are written against standard multidimensional arrays and straightforward loops so the behavior mirrors
/// higher-performance backends while remaining easy to debug, test, and teach. Use this backend when GPU acceleration
/// is unavailable, when numerical traceability matters more than throughput, or as a correctness oracle for other
/// implementations.
/// </remarks>
public class OperationsArray : IOperations
{
    #region Backend Management

    public virtual OperationBackendType BackendType => OperationBackendType.CpuArrays;

    #endregion

    #region Loss Functions

    /// <summary>
    /// Calculates the Softmax Cross-Entropy Loss for a batch of predictions and targets.
    /// </summary>
    /// <param name="logits">The predicted logits.</param>
    /// <param name="target">The target labels.</param>
    /// <param name="softmaxOutput">The output of the softmax function.</param>
    /// <param name="eps"></param>
    /// <returns>The calculated loss value.</returns>
    public virtual float SoftmaxCrossEntropyLoss(float[,] logits, float[,] target, out float[,] softmaxOutput, float eps = 1e-7f)
    {
        Debug.Assert(logits.Length == target.Length, "Predicted and target arrays must have the same length.");

        int batchSize = logits.GetLength(0);

        Debug.Assert(batchSize > 0, "Batch size must be greater than zero.");

        softmaxOutput = logits.SoftmaxStable();

        // Clip the probabilities to avoid log(0) and log(1).
        float[,] clippedSoftmax = softmaxOutput.Clip(eps, 1 - eps);
        return -clippedSoftmax.Log().MultiplyElementwise(target).Sum() / batchSize;
    }

    public virtual float[,] SoftmaxCrossEntropyLossGradient(float[,] softmaxOutput, float[,] target)
    {
        Debug.Assert(softmaxOutput.Length == target.Length, "Predicted and target arrays must have the same length.");

        int batchSize = softmaxOutput.GetLength(0);

        Debug.Assert(batchSize > 0, "Batch size must be greater than zero.");

        return softmaxOutput.Subtract(target).Divide(batchSize);
    }

    public virtual float SigmoidBinaryCrossEntropyLoss(float[,] logits, float[,] target, out float[,] sigmoidOutput, float eps = 1E-07F)
    {
        Debug.Assert(logits.Length == target.Length, "Predicted and target arrays must have the same length.");

        int batchSize = logits.GetLength(0);

        Debug.Assert(batchSize > 0, "Batch size must be greater than zero.");

        sigmoidOutput = logits.Sigmoid();

        // Clip the predicted probabilities to avoid log(0) and log(1).
        float[,] clippedSigmoid = sigmoidOutput.Clip(eps, 1 - eps);

        float[,] oneMinusSigmoid = clippedSigmoid.AsOnes().Subtract(clippedSigmoid);
        float[,] oneMinusSigmoidLog = oneMinusSigmoid.Log();
        float[,] oneMinusTarget = target.AsOnes().Subtract(target);
        float[,] sigmoidLog = clippedSigmoid.Log();

        float[,] res = target
            .MultiplyElementwise(sigmoidLog)
            .Add(oneMinusTarget
                .MultiplyElementwise(oneMinusSigmoidLog)
            );

        return -res.Sum() / batchSize;
    }

    public virtual float[,] SigmoidBinaryCrossEntropyLossGradient(float[,] sigmoidOutput, float[,] target)
    {
        Debug.Assert(sigmoidOutput.Length == target.Length, "Predicted and target arrays must have the same length.");

        int batchSize = sigmoidOutput.GetLength(0);

        Debug.Assert(batchSize > 0, "Batch size must be greater than zero.");

        return sigmoidOutput.Subtract(target).Divide(batchSize);
    }

    public virtual float NLLLoss(float[,] logProbabilities, float[,] target)
    {
        Debug.Assert(logProbabilities.Length == target.Length, "Predicted and target arrays must have the same length.");

        int batchSize = logProbabilities.GetLength(0);

        Debug.Assert(batchSize > 0, "Batch size must be greater than zero.");

        return -logProbabilities
            .MultiplyElementwise(target)
            .Sum() / batchSize;
    }

    public virtual float[,] NLLLossGradient(float[,] logProbabilities, float[,] target)
    {
        Debug.Assert(logProbabilities.Length == target.Length, "Predicted and target arrays must have the same length.");

        int batchSize = logProbabilities.GetLength(0);

        Debug.Assert(batchSize > 0, "Batch size must be greater than zero.");

        return target.Multiply(-1f / batchSize);
    }

    /// <summary>
    /// Calculates the Log-Softmax Cross-Entropy Loss for a batch of predictions and targets.
    /// </summary>
    /// <param name="logits">The predicted logits.</param>
    /// <param name="target">The target labels.</param>
    /// <param name="softmaxOutput">The output of the softmax function.</param>
    /// <returns>The calculated loss value.</returns>
    /// <remarks>
    /// This method computes the Log-Softmax Cross-Entropy Loss, which is numerically more stable than
    /// computing the softmax followed by the log and cross-entropy separately. It avoids potential
    /// overflow or underflow issues by combining the operations in a single step.
    /// </remarks>
    public virtual float LogSoftmaxCrossEntropyLoss(float[,] logits, float[,] target, out float[,] softmaxOutput)
    {
        Debug.Assert(logits.Length == target.Length, "Predicted and target arrays must have the same length.");

        int batchSize = logits.GetLength(0);

        Debug.Assert(batchSize > 0, "Batch size must be greater than zero.");

        int classes = logits.GetLength(1);

        softmaxOutput = new float[batchSize, classes];

        float loss = 0f;

        for (int i = 0; i < batchSize; i++)
        {
            // Find maximum logit
            float max = logits[i, 0];
            for (int j = 1; j < classes; j++)
            {
                if (logits[i, j] > max)
                    max = logits[i, j];
            }

            // Compute exp(z-max) and sum
            float sumExp = 0f;
            for (int j = 0; j < classes; j++)
            {
                float exp = MathF.Exp(logits[i, j] - max);
                softmaxOutput[i, j] = exp;   // temporarily store exp(...)
                sumExp += exp;
            }

            // Compute log(sum(exp))
            float logSumExp = max + MathF.Log(sumExp);

            // Finish softmax and accumulate loss
            float invSumExp = 1f / sumExp;
            for (int j = 0; j < classes; j++)
            {
                softmaxOutput[i, j] *= invSumExp; // multiplication is faster than division
                loss -= target[i, j] * (logits[i, j] - logSumExp);
            }
        }

        return loss / batchSize;
    }

    public virtual float MeanSquaredErrorLoss(float[,] predicted, float[,] target, out float[,] errors, MseReduction mseReduction)
    {
        Debug.Assert(predicted.Length == target.Length, "Predicted and target arrays must have the same length.");

        errors = predicted.Subtract(target);

        int reductionDivisor = mseReduction == MseReduction.ElementMean
            ? errors.Length // all elements 
            : errors.GetLength(0); // batch size (first dimension)

        Debug.Assert(reductionDivisor > 0, "Reduction divisor must be greater than zero.");

        return errors.Power(2).Sum() / reductionDivisor;
    }

    public virtual float[,] MeanSquaredErrorLossGradient(float[,] errors, MseReduction mseReduction)
    {
        int reductionDivisor = mseReduction == MseReduction.ElementMean
           ? errors.Length // all elements 
           : errors.GetLength(0); // batch size (first dimension)

        Debug.Assert(reductionDivisor > 0, "Reduction divisor must be greater than zero.");

        return errors.Multiply(2f / reductionDivisor);
    }

    public virtual float MeanSquaredErrorLoss(float[,,,] predicted, float[,,,] target, out float[,,,] errors, MseReduction mseReduction)
    {
        Debug.Assert(predicted.Length == target.Length, "Predicted and target arrays must have the same length.");

        errors = predicted.Subtract(target);

        int reductionDivisor = mseReduction == MseReduction.ElementMean
            ? errors.Length // all elements 
            : errors.GetLength(0); // batch size (first dimension)

        Debug.Assert(reductionDivisor > 0, "Reduction divisor must be greater than zero.");

        return errors.Power(2).Sum() / reductionDivisor;
    }

    public virtual float[,,,] MeanSquaredErrorLossGradient(float[,,,] errors, MseReduction mseReduction)
    {
        int reductionDivisor = mseReduction == MseReduction.ElementMean
           ? errors.Length // all elements 
           : errors.GetLength(0); // batch size (first dimension)

        Debug.Assert(reductionDivisor > 0, "Reduction divisor must be greater than zero.");

        return errors.Multiply(2f / reductionDivisor);
    }

    #endregion

    #region Activations Functions

    public virtual float[,] BipolarSigmoidOutput(float[,] input, float scale)
        => input.Sigmoid().Add(-0.5f).Multiply(scale);

    public virtual float[,] BipolarSigmoidInputGradient(float[,] outputGradient, float[,] output, float scale)
    {
        Debug.Assert(scale != 0f, "Scale must be non-zero.");

        // Given the output gradient (dL/dy), the function calculates the input gradient (dL/dx).
        // Output = scale * (σ(x) - 0.5)  =>  σ(x) = (Output/scale) + 0.5
        // d/dx[scale * (σ(x) - 0.5)] = scale * σ(x) * (1 - σ(x))
        // Therefore, the input gradient is computed as: dL/dx = dL/dy * scale * σ(x) * (1 - σ(x)).
        float[,] sigma = output.Divide(scale).Add(0.5f);
        float[,] sigmoidBackward = sigma.MultiplyElementwise(sigma.AsOnes().Subtract(sigma)).Multiply(scale);
        return outputGradient.MultiplyElementwise(sigmoidBackward);
    }

    public virtual float[,,,] LeakyReLUOutput(float[,,,] input, float alpha = 0.01F, float beta = 1)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);
        int dim4 = input.GetLength(3);
        float[,,,] output = new float[dim1, dim2, dim3, dim4];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    for (int l = 0; l < dim4; l++)
                    {
                        output[i, j, k, l] = input[i, j, k, l] > 0 ? input[i, j, k, l] * beta : input[i, j, k, l] * alpha;
                    }
                }
            }
        }
        return output;
    }

    public virtual float[,,,] LeakyReLUInputGradient(float[,,,] outputGradient, float[,,,] input, float alfa, float beta)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);
        int dim4 = input.GetLength(3);
        float[,,,] inputGradient = new float[dim1, dim2, dim3, dim4];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    for (int l = 0; l < dim4; l++)
                    {
                        inputGradient[i, j, k, l] = input[i, j, k, l] > 0 ? outputGradient[i, j, k, l] * beta : outputGradient[i, j, k, l] * alfa;
                    }
                }
            }
        }
        return inputGradient;
    }

    public virtual float[,,] LeakyReLUOutput(float[,,] input, float alpha = 0.01F, float beta = 1)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);
        float[,,] output = new float[dim1, dim2, dim3];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    output[i, j, k] = input[i, j, k] > 0 ? input[i, j, k] * beta : input[i, j, k] * alpha;
                }
            }
        }
        return output;
    }

    public virtual float[,,] LeakyReLUInputGradient(float[,,] outputGradient, float[,,] input, float alfa, float beta)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);
        float[,,] inputGradient = new float[dim1, dim2, dim3];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    inputGradient[i, j, k] = input[i, j, k] > 0 ? outputGradient[i, j, k] * beta : outputGradient[i, j, k] * alfa;
                }
            }
        }
        return inputGradient;
    }

    public virtual float[,] LeakyReLUOutput(float[,] input, float alpha = 0.01f, float beta = 1f)
    {
        int rows = input.GetLength(0);
        int columns = input.GetLength(1);
        float[,] res = new float[rows, columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                float value = input[i, j];
                res[i, j] = value >= 0 ? value * beta : value * alpha;
            }
        }
        return res;
    }

    public virtual float[,] LeakyReLUInputGradient(float[,] outputGradient, float[,] input, float alfa, float beta)
    {
        int rows = input.GetLength(0);
        int cols = input.GetLength(1);
        float[,] inputGradient = new float[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                inputGradient[i, j] = input[i, j] > 0 ? outputGradient[i, j] * beta : outputGradient[i, j] * alfa;
            }
        }
        return inputGradient;
    }

    // TODO: all these activation operations in the array version should be moved to ActivationRoutines.cs
    public virtual float[,] ReLUOutput(float[,] input, float beta = 1f)
    {
        int rows = input.GetLength(0);
        int columns = input.GetLength(1);
        float[,] res = new float[rows, columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                float value = input[i, j];
                res[i, j] = value >= 0 ? value * beta : 0;
            }
        }
        return res;
    }

    public virtual float[,] ReLUInputGradient(float[,] outputGradient, float[,] input, float beta)
    {
        int rows = input.GetLength(0);
        int cols = input.GetLength(1);
        float[,] inputGradient = new float[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                inputGradient[i, j] = input[i, j] > 0 ? outputGradient[i, j] * beta : 0f;
            }
        }
        return inputGradient;
    }

    public virtual float[,,] ReLUOutput(float[,,] input, float beta = 1f)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);

        float[,,] output = new float[dim1, dim2, dim3];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    float value = input[i, j, k];
                    output[i, j, k] = value >= 0 ? value * beta : 0;
                }
            }
        }
        return output;
    }

    public virtual float[,,] ReLUInputGradient(float[,,] outputGradient, float[,,] input, float beta)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);

        float[,,] inputGradient = new float[dim1, dim2, dim3];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    inputGradient[i, j, k] = input[i, j, k] > 0 ? outputGradient[i, j, k] * beta : 0f;
                }
            }
        }
        return inputGradient;
    }

    public virtual float[,,,] ReLUOutput(float[,,,] input, float beta = 1f)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);
        int dim4 = input.GetLength(3);

        float[,,,] output = new float[dim1, dim2, dim3, dim4];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    for (int l = 0; l < dim4; l++)
                    {
                        float value = input[i, j, k, l];
                        output[i, j, k, l] = value >= 0 ? value * beta : 0;
                    }
                }
            }
        }
        return output;
    }

    public virtual float[,,,] ReLUInputGradient(float[,,,] outputGradient, float[,,,] input, float beta)
    {
        int dim1 = input.GetLength(0);
        int dim2 = input.GetLength(1);
        int dim3 = input.GetLength(2);
        int dim4 = input.GetLength(3);

        float[,,,] inputGradient = new float[dim1, dim2, dim3, dim4];
        for (int i = 0; i < dim1; i++)
        {
            for (int j = 0; j < dim2; j++)
            {
                for (int k = 0; k < dim3; k++)
                {
                    for (int l = 0; l < dim4; l++)
                    {
                        inputGradient[i, j, k, l] = input[i, j, k, l] > 0 ? outputGradient[i, j, k, l] * beta : 0f;
                    }
                }
            }
        }
        return inputGradient;
    }

    public virtual float[,] SigmoidOutput(float[,] input)
        => input.Sigmoid();

    public virtual float[,] SigmoidInputGradient(float[,] outputGradient, float[,] output)
    {
        // The CalcInputGradient function computes the gradient of the loss with respect to the input of the Sigmoid function.
        // This is done using the chain rule of calculus. Given the output gradient (dL/dy), the function calculates the input gradient (dL/dx).
        // The derivative of the Sigmoid function σ(x) = 1 / (1 + exp(-x)) is σ(x) * (1 - σ(x)).
        // Therefore, the input gradient is computed as: dL/dx = dL/dy * σ(x) * (1 - σ(x)).
        // The elementwise multiplication of the output gradient and the derivative of the Sigmoid function is returned as the input gradient.
        // σ(x) => Output
        // dL/dy => outputGradient
        // dl/dx => inputGradient
        float[,] sigmoidBackward = output.MultiplyElementwise(output.AsOnes().Subtract(output));
        return outputGradient.MultiplyElementwise(sigmoidBackward);
    }

    public virtual float[,] SoftplusOutput(float[,] input)
        => input.Softplus();

    public virtual float[,] SoftplusInputGradient(float[,] outputGradient, float[,] output)
    {
        // The CalcInputGradient function computes the gradient of the loss with respect to the input of the Softplus function.
        // This is done using the chain rule of calculus. Given the output gradient (dL/dy), the function calculates the input gradient (dL/dx).
        // The derivative of the Softplus function softplus(x) = ln(1 + exp(x)) is σ(x) = 1 / (1 + exp(-x)), which is the Sigmoid function.
        // Therefore, the input gradient is computed as: dL/dx = dL/dy * σ(x).
        // The elementwise multiplication of the output gradient and the derivative of the Softplus function is returned as the input gradient.
        // σ(x) => Output
        // dL/dy => outputGradient
        // dl/dx => inputGradient
        float[,] sigmoidBackward = output.Sigmoid();
        return outputGradient.MultiplyElementwise(sigmoidBackward);
    }

    public virtual float[,] SoftsignOutput(float[,] input) => input.DivideElementwise(input.Abs().Add(1f));

    public virtual float[,] SoftsignInputGradient(float[,] outputGradient, float[,] input)
    {
        float[,] onePlusAbs = input.Abs().Add(1f);
        float[,] onePlusAbsSquared = onePlusAbs.MultiplyElementwise(onePlusAbs);
        return outputGradient.DivideElementwise(onePlusAbsSquared);
    }

    public virtual float[,] TanhOutput(float[,] input)
        => input.Tanh();

    public virtual float[,] TanhInputGradient(float[,] outputGradient, float[,] output)
    {
        // The TanhInputGradient function computes the gradient of the loss with respect to the input of the Tanh function.
        // This is done using the chain rule of calculus. Given the output gradient (dL/dy), the function calculates the input gradient (dL/dx).
        // The derivative of the Tanh function tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x)) is 1 - tanh(x)^2.
        // Therefore, the input gradient is computed as: dL/dx = dL/dy * (1 - tanh(x)^2).
        // The elementwise multiplication of the output gradient and the derivative of the Tanh function is returned as the input gradient.
        // tanh(x) => Output
        // dL/dy => outputGradient
        // dl/dx => inputGradient
        float[,] tanhBackward = output.AsOnes().Subtract(output.MultiplyElementwise(output));
        return outputGradient.MultiplyElementwise(tanhBackward);
    }

    public virtual float[,,,] TanhOutput(float[,,,] input)
        => input.Tanh();

    public virtual float[,,,] TanhInputGradient(float[,,,] outputGradient, float[,,,] output)
    {
        // The TanhInputGradient function computes the gradient of the loss with respect to the input of the Tanh function.
        // This is done using the chain rule of calculus. Given the output gradient (dL/dy), the function calculates the input gradient (dL/dx).
        // The derivative of the Tanh function tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x)) is 1 - tanh(x)^2.
        // Therefore, the input gradient is computed as: dL/dx = dL/dy * (1 - tanh(x)^2).
        // The elementwise multiplication of the output gradient and the derivative of the Tanh function is returned as the input gradient.
        // tanh(x) => Output
        // dL/dy => outputGradient
        // dl/dx => inputGradient
        float[,,,] tanhBackward = output.AsOnes().Subtract(output.MultiplyElementwise(output));
        return outputGradient.MultiplyElementwise(tanhBackward);
    }

    /* Placed here for reference, but not used in the current implementation. The TanhInputGradient method above is preferred for clarity
    public static float[,,,] MultiplyByTanhDerivative(this float[,,,] outputGradient, float[,,,] output)
    {
        // The CalcInputGradient function computes the gradient of the loss with respect to the input of the Tanh function.
        // This is done using the chain rule of calculus. Given the output gradient (dL/dy), the function calculates the input gradient (dL/dx).
        // The derivative of the Tanh function tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x)) is 1 - tanh(x)^2.
        // Therefore, the input gradient is computed as: dL/dx = dL/dy * (1 - tanh(x)^2).
        // The elementwise multiplication of the output gradient and the derivative of the Tanh function is returned as the input gradient.
        // tanh(x) => Output
        // dL/dy => outputGradient
        // dl/dx => inputGradient

        int d0 = outputGradient.GetLength(0);
        int d1 = outputGradient.GetLength(1);
        int d2 = outputGradient.GetLength(2);
        int d3 = outputGradient.GetLength(3);

        Debug.Assert(d0 > 0 && d1 > 0 && d2 > 0 && d3 > 0, "All dimensions must be greater than zero.");
        Debug.Assert(output.GetLength(0) == d0 && output.GetLength(1) == d1 && output.GetLength(2) == d2 && output.GetLength(3) == d3, "Shapes of outputGradient and output must match for elementwise operations.");

        float[,,,] result = new float[d0, d1, d2, d3];

        for (int i = 0; i < d0; i++)
        {
            for (int j = 0; j < d1; j++)
            {
                for (int k = 0; k < d2; k++)
                {
                    for (int l = 0; l < d3; l++)
                    {
                        float y = output[i, j, k, l];
                        float dy = outputGradient[i, j, k, l];
                        float tanhDerivative = 1f - (y * y);
                        result[i, j, k, l] = dy * tanhDerivative;
                    }
                }
            }
        }
        return result;
    }*/

    public virtual float[,] TanhInputScaledInputGradient(float[,] outputGradient, float[,] output, float scale)
    {
        float[,] deriv = output
           .AsOnes()
           .Subtract(output.MultiplyElementwise(output))
           .Multiply(1f / scale); // Multiple by a reciprocal scale is quicker than Divide by scale

        return outputGradient.MultiplyElementwise(deriv);
    }

    public virtual float[,] TanhInputScaledOutput(float[,] input, float scale)
        => input.Multiply(1f / scale).Tanh();  // Multiple by a reciprocal scale is quicker than Divide by scale

    #endregion

    #region Parametric Operations

    #region Bias Addition Operations

    public virtual float[,] BiasAddOutput(float[,] input, float[] bias)
        => input.AddRow(bias);

    public virtual float[] BiasAddParamGradient(float[,] outputGradient)
        => outputGradient.SumByColumns();

    #endregion

    #region Bias Addition Conv1D Operations

    /// <summary>
    /// Applies a bias vector to the output of a 1-dimensional convolution operation.
    /// </summary>
    /// <remarks>
    /// Each value in the bias array is added to the corresponding channel across all batches and positions. The method
    /// does not modify the input array.
    /// </remarks>
    /// <param name="input">
    /// A three-dimensional array representing the output of a 1D convolution, with shape [batch, kernels (output
    /// channels), outputLength].
    /// </param>
    /// <param name="bias">
    /// A one-dimensional array containing the bias values to add to each channel. The length must match the number of
    /// channels in the input.
    /// </param>
    /// <returns>
    /// A three-dimensional array of the same shape as the input, with the bias added to each channel.
    /// </returns>
    public virtual float[,,] BiasAddConv1DOutput(float[,,] input, float[] bias)
    {
        int channels = input.GetLength(1);
        Debug.Assert(channels == bias.Length, "The length of the bias array must match the number of channels in the input.");

        int batchSize = input.GetLength(0);

        int outputLength = input.GetLength(2);

        float[,,] output = new float[batchSize, channels, outputLength];
        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int l = 0; l < outputLength; l++)
                {
                    output[b, c, l] = input[b, c, l] + bias[c];
                }
            }
        }
        return output;
    }

    public virtual float[] BiasAddConv1DParamGradient(float[,,] outputGradient)
    {
        int channels = outputGradient.GetLength(1);
        int batchSize = outputGradient.GetLength(0);
        int outputLength = outputGradient.GetLength(2);
        float[] paramGradient = new float[channels];
        for (int c = 0; c < channels; c++)
        {
            float sum = 0.0f;
            for (int b = 0; b < batchSize; b++)
            {
                for (int l = 0; l < outputLength; l++)
                {
                    sum += outputGradient[b, c, l];
                }
            }
            paramGradient[c] = sum;
        }
        return paramGradient;
    }

    #endregion

    #region Bias Addition Conv2D Operations

    public virtual float[,,,] BiasAddConv2DOutput(float[,,,] input, float[] bias)
    {
        // Input: [batch, kernels, outputHeight, outputWidth]
        int batchSize = input.GetLength(0);
        int channels = input.GetLength(1);
        int outputHeight = input.GetLength(2);
        int outputWidth = input.GetLength(3);

        Debug.Assert(channels == bias.Length, "The length of the bias array must match the number of channels in the input.");

        float[,,,] output = new float[batchSize, channels, outputHeight, outputWidth];
        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int h = 0; h < outputHeight; h++)
                {
                    for (int w = 0; w < outputWidth; w++)
                    {
                        output[b, c, h, w] = input[b, c, h, w] + bias[c];
                    }
                }
            }
        }

        return output;
    }

    public virtual float[] BiasAddConv2DParamGradient(float[,,,] outputGradient)
    {
        int channels = outputGradient.GetLength(1);
        int batchSize = outputGradient.GetLength(0);
        int outputHeight = outputGradient.GetLength(2);
        int outputWidth = outputGradient.GetLength(3);
        float[] paramGradient = new float[channels];
        for (int c = 0; c < channels; c++)
        {
            float sum = 0.0f;
            for (int b = 0; b < batchSize; b++)
            {
                for (int h = 0; h < outputHeight; h++)
                {
                    for (int w = 0; w < outputWidth; w++)
                    {
                        sum += outputGradient[b, c, h, w];
                    }
                }
            }
            paramGradient[c] = sum;
        }
        return paramGradient;
    }

    #endregion

    #region Convolution 1D Operations

    public virtual float[,,] Convolve1DOutput(float[,,] input, float[,,] weights, int padding, int stride = 1, int dilatation = 1)
    {
        int batchSize = input.GetLength(0);
        int inputChannels = input.GetLength(1);
        int inputLength = input.GetLength(2);

        int outputChannels = weights.GetLength(1);
        int kernelLength = weights.GetLength(2);

        Debug.Assert(weights.GetLength(0) == inputChannels);

        int effectiveInputLength = inputLength + 2 * padding;
        int effectiveKernelLength = kernelLength + (dilatation - 1) * (kernelLength - 1);

        int outputLength = (effectiveInputLength - effectiveKernelLength) / stride + 1;

        float[,,] output = new float[batchSize, outputChannels, outputLength];

        for (int b = 0; b < batchSize; b++)
        {
            for (int oc = 0; oc < outputChannels; oc++)
            {
                for (int ol = 0; ol < outputLength; ol++)
                {
                    float sum = 0.0f;
                    for (int ic = 0; ic < inputChannels; ic++)
                    {
                        for (int kl = 0; kl < kernelLength; kl++)
                        {
                            int il = ol * stride + kl * dilatation - padding;
                            if (il >= 0 && il < inputLength)
                            {
                                sum += input[b, ic, il] * weights[ic, oc, kl];
                            }
                        }
                    }
                    output[b, oc, ol] = sum;
                }
            }
        }

        return output;
    }

    public virtual float[,,] Convolve1DInputGradient(float[,,] input, float[,,] weights, float[,,] outputGradient, int padding, int stride = 1, int dilatation = 0)
    {
        int inputChannels = input.GetLength(1);
        int inputLength = input.GetLength(2);

        int batchSize = outputGradient.GetLength(0);
        int outputChannels = outputGradient.GetLength(1);
        int outputLength = outputGradient.GetLength(2);

        int kernelLength = weights.GetLength(2);

        Debug.Assert(weights.GetLength(0) == inputChannels);

        float[,,] inputGradient = new float[batchSize, inputChannels, inputLength];

        for (int b = 0; b < batchSize; b++)
        {
            for (int ic = 0; ic < inputChannels; ic++)
            {
                for (int il = 0; il < inputLength; il++)
                {
                    float sum = 0.0f;
                    for (int oc = 0; oc < outputChannels; oc++)
                    {
                        for (int kl = 0; kl < kernelLength; kl++)
                        {
                            int ol = (il + padding - kl * dilatation) / stride;
                            if (ol >= 0 && ol < outputLength && (il + padding - kl * dilatation) % stride == 0)
                            {
                                sum += outputGradient[b, oc, ol] * weights[ic, oc, kl];
                            }
                        }
                    }
                    inputGradient[b, ic, il] += sum;
                }
            }
        }
        return inputGradient;
    }

    public virtual float[,,] Convolve1DParamGradient(float[,,] input, float[,,] outputGradient, int kernelLength, int padding, int stride, int dilatation)
    {
        int inputChannels = input.GetLength(1);
        int inputLength = input.GetLength(2);

        int batchSize = outputGradient.GetLength(0);
        int outputChannels = outputGradient.GetLength(1);
        int outputLength = outputGradient.GetLength(2);

        float[,,] paramGradient = new float[inputChannels, outputChannels, kernelLength];
        for (int b = 0; b < batchSize; b++)
        {
            for (int ic = 0; ic < inputChannels; ic++)
            {
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    for (int kl = 0; kl < kernelLength; kl++)
                    {
                        float sum = 0.0f;
                        for (int ol = 0; ol < outputLength; ol++)
                        {
                            int il = ol * stride + kl * dilatation - padding;
                            if (il >= 0 && il < inputLength)
                            {
                                sum += outputGradient[b, oc, ol] * input[b, ic, il];
                            }
                        }
                        paramGradient[ic, oc, kl] += sum;
                    }
                }
            }
        }
        return paramGradient;
    }

    #endregion

    #region Convolution 2D Operations

    public virtual float[,,,] Convolve2DOutput(float[,,,] input, float[,,,] weights, int paddingHeight, int paddingWidth, int strideHeight = 1, int strideWidth = 1, int dilatationHeight = 1, int dilatationWidth = 1)
    {
        int batchSize = input.GetLength(0);
        int inputChannels = input.GetLength(1);
        int inputHeight = input.GetLength(2);
        int inputWidth = input.GetLength(3);

        int weightChannels = weights.GetLength(0);
        int outputChannels = weights.GetLength(1);
        int kernelHeight = weights.GetLength(2);
        int kernelWidth = weights.GetLength(3);

        Debug.Assert(weightChannels == inputChannels);

        int effectiveInputHeight = inputHeight + 2 * paddingHeight;
        int effectiveInputWidth = inputWidth + 2 * paddingWidth;

        int effectiveKernelHeight = kernelHeight + (dilatationHeight - 1) * (kernelHeight - 1);
        int effectiveKernelWidth = kernelWidth + (dilatationWidth - 1) * (kernelWidth - 1);

        int outputHeight = (effectiveInputHeight - effectiveKernelHeight) / strideHeight + 1;
        int outputWidth = (effectiveInputWidth - effectiveKernelWidth) / strideWidth + 1;

        float[,,,] output = new float[batchSize, outputChannels, outputHeight, outputWidth];

        for (int b = 0; b < batchSize; b++)
        {
            for (int oc = 0; oc < outputChannels; oc++)
            {
                for (int oh = 0; oh < outputHeight; oh++)
                {
                    for (int ow = 0; ow < outputWidth; ow++)
                    {
                        float sum = 0.0f;
                        for (int ic = 0; ic < inputChannels; ic++)
                        {
                            for (int kh = 0; kh < kernelHeight; kh++)
                            {
                                int ih = oh * strideHeight + kh * dilatationHeight - paddingHeight;
                                for (int kw = 0; kw < kernelWidth; kw++)
                                {
                                    int iw = ow * strideWidth + kw * dilatationWidth - paddingWidth;
                                    if (ih >= 0 && ih < inputHeight && iw >= 0 && iw < inputWidth)
                                    {
                                        sum += input[b, ic, ih, iw] * weights[ic, oc, kh, kw];
                                    }
                                }
                            }
                        }
                        output[b, oc, oh, ow] = sum;
                    }
                }
            }
        }

        return output;

    }

    public virtual float[,,,] Convolve2DInputGradient(float[,,,] input, float[,,,] weights, float[,,,] outputGradient, int paddingHeight, int paddingWidth, int strideHeight = 1, int strideWidth = 1, int dilatationHeight = 1, int dilatationWidth = 1)
    {
        int batchSize = outputGradient.GetLength(0);
        int inputChannels = input.GetLength(1);
        int inputHeight = input.GetLength(2);
        int inputWidth = input.GetLength(3);

        int outputChannels = outputGradient.GetLength(1);
        int outputGradientHeight = outputGradient.GetLength(2);
        int outputGradientWidth = outputGradient.GetLength(3);

        int kernelHeight = weights.GetLength(2);
        int kernelWidth = weights.GetLength(3);

        Debug.Assert(weights.GetLength(0) == inputChannels);

        float[,,,] inputGradient = new float[batchSize, inputChannels, inputHeight, inputWidth];

        for (int b = 0; b < batchSize; b++)
        {
            for (int ic = 0; ic < inputChannels; ic++)
            {
                for (int ih = 0; ih < inputHeight; ih++)
                {
                    for (int iw = 0; iw < inputWidth; iw++)
                    {
                        float sum = 0.0f;
                        for (int oc = 0; oc < outputChannels; oc++)
                        {
                            for (int kh = 0; kh < kernelHeight; kh++)
                            {
                                for (int kw = 0; kw < kernelWidth; kw++)
                                {
                                    int oh = Math.DivRem(ih + paddingHeight - kh * dilatationHeight, strideHeight, out int remH);
                                    int ow = Math.DivRem(iw + paddingWidth - kw * dilatationWidth, strideWidth, out int remW);
                                    if (oh >= 0 && oh < outputGradientHeight && remH == 0
                                        && ow >= 0 && ow < outputGradientWidth && remW == 0
                                    )
                                    {
                                        sum += outputGradient[b, oc, oh, ow] * weights[ic, oc, kh, kw];
                                    }
                                }
                            }
                        }
                        inputGradient[b, ic, ih, iw] = sum;
                    }
                }
            }
        }

        return inputGradient;

    }

    public virtual float[,,,] Convolve2DParamGradient(float[,,,] input, float[,,,] outputGradient, int kernelHeight, int kernelWidth, int paddingHeight, int paddingWidth, int strideHeight = 1, int strideWidth = 1, int dilatationHeight = 1, int dilatationWidth = 1)
    {
        int batchSize = outputGradient.GetLength(0);

        int inputChannels = input.GetLength(1);
        int inputHeight = input.GetLength(2);
        int inputWidth = input.GetLength(3);

        int outputChannels = outputGradient.GetLength(1);
        int outputGradientHeight = outputGradient.GetLength(2);
        int outputGradientWidth = outputGradient.GetLength(3);

        float[,,,] paramGradient = new float[inputChannels, outputChannels, kernelHeight, kernelWidth];

        for (int b = 0; b < batchSize; b++)
        {
            for (int ic = 0; ic < inputChannels; ic++)
            {
                for (int oc = 0; oc < outputChannels; oc++)
                {
                    for (int kh = 0; kh < kernelHeight; kh++)
                    {
                        for (int kw = 0; kw < kernelWidth; kw++)
                        {
                            float sum = 0.0f;
                            for (int oh = 0; oh < outputGradientHeight; oh++)
                            {
                                for (int ow = 0; ow < outputGradientWidth; ow++)
                                {
                                    int ih = oh * strideHeight + kh * dilatationHeight - paddingHeight;
                                    int iw = ow * strideWidth + kw * dilatationWidth - paddingWidth;
                                    if (ih >= 0 && ih < inputHeight && iw >= 0 && iw < inputWidth)
                                    {
                                        sum += outputGradient[b, oc, oh, ow] * input[b, ic, ih, iw];
                                    }
                                }
                            }
                            paramGradient[ic, oc, kh, kw] += sum;
                        }
                    }
                }
            }
        }

        return paramGradient;
    }

    #endregion

    #region Weight Multiplication Operations

    public virtual float[,] WeightMultiplyOutput(float[,] input, float[,] weights)
    => input.MultiplyDot(weights);

    public virtual float[,] WeightMultiplyInputGradient(float[,] outputGradient, float[,] weights)
        => outputGradient.MultiplyDot(weights.Transpose());

    public virtual float[,] WeightMultiplyParamGradient(float[,] input, float[,] outputGradient)
        => input.Transpose().MultiplyDot(outputGradient);

    #endregion

    #endregion

    #region Dropout

    public virtual float[,] DropoutOutput(float[,] input, bool inference, float keepProb, SeededRandom? random, out float[,]? mask)
    {
        if (inference)
        {
            mask = null;
            return input.Multiply(keepProb);
        }
        else
        {
            mask = input.AsZeroOnes(keepProb, random ?? new());
            return input.MultiplyElementwise(mask);
        }
    }

    public virtual float[,] DropoutInputGradient(float[,] outputGradient, float[,] mask)
        => outputGradient.MultiplyElementwise(mask);

    public virtual float[,,] DropoutOutput(float[,,] input, bool inference, float keepProb, SeededRandom? random, out float[,,]? mask)
    {
        if (inference)
        {
            mask = null;
            return input.Multiply(keepProb);
        }
        else
        {
            mask = input.AsZeroOnes(keepProb, random ?? new());
            return input.MultiplyElementwise(mask);
        }
    }

    public virtual float[,,] DropoutInputGradient(float[,,] outputGradient, float[,,] mask)
        => outputGradient.MultiplyElementwise(mask);

    public virtual float[,,,] DropoutOutput(float[,,,] input, bool inference, float keepProb, SeededRandom? random, out float[,,,]? mask)
    {
        if (inference)
        {
            mask = null;
            return input.Multiply(keepProb);
        }
        else
        {
            mask = input.AsZeroOnes(keepProb, random ?? new());
            return input.MultiplyElementwise(mask);
        }
    }

    public float[,,,] DropoutInputGradient(float[,,,] outputGradient, float[,,,] mask)
        => outputGradient.MultiplyElementwise(mask);

    public virtual float[,] InvertedDropoutOutput(float[,] input, bool inference, float keepProb, SeededRandom? random, out float[,]? mask)
    {
        if (inference)
        {
            mask = null;
            return input;
        }
        else
        {
            float multiplier = 1f / keepProb;
            mask = input.AsZeroOnes(keepProb, random ?? new());
            return input.MultiplyElementwise(mask).Multiply(multiplier);
        }
    }

    public float[,] InvertedDropoutInputGradient(float[,] outputGradient, float[,] mask, float keepProb)
    {
        float multiplier = 1f / keepProb;
        return outputGradient.MultiplyElementwise(mask).Multiply(multiplier);
    }

    #endregion

    #region Transformations

    public virtual float[,] Flatten(float[,,,] source)
    {
        // Flattent the source for each batch

        int batchSize = source.GetLength(0);
        int channels = source.GetLength(1);
        int height = source.GetLength(2);
        int width = source.GetLength(3);

        float[,] res = new float[batchSize, channels * height * width];

        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int h = 0; h < height; h++)
                {
                    for (int w = 0; w < width; w++)
                    {
                        int index = c * height * width + h * width + w;
                        res[b, index] = source[b, c, h, w];
                    }
                }
            }
        }

        return res;
    }

    public virtual float[,,,] Unflatten(float[,] source, float[,,,] targetSize)
    {
        //int batchSize = targetSize.GetLength(0);
        int channels = targetSize.GetLength(1);
        int height = targetSize.GetLength(2);
        int width = targetSize.GetLength(3);

        return Unflatten(source, channels, height, width);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public virtual float[,,,] Unflatten(float[,] source, int channels, int height, int width)
    {
        int batchSize = source.GetLength(0);

        float[,,,] res = new float[batchSize, channels, height, width];

        for (int b = 0; b < batchSize; b++) // batch
        {
            for (int c = 0; c < channels; c++) // channels
            {
                for (int h = 0; h < height; h++) // height
                {
                    for (int w = 0; w < width; w++) // width
                    {
                        int index = c * height * width + h * width + w;
                        res[b, c, h, w] = source[b, index];
                    }
                }
            }
        }

        return res;
    }

    public virtual float[,,] MaxPooling1DOutput(float[,,] input, int size, out int[,,] maxIndices)
    {
        int batchSize = input.GetLength(0);
        int channels = input.GetLength(1);
        int length = input.GetLength(2);

        Debug.Assert(length % size == 0, "Input length must be divisible by pooling size.");

        int outputLength = length / size;

        float[,,] output = new float[batchSize, channels, outputLength];
        maxIndices = new int[batchSize, channels, outputLength];

        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int ol = 0; ol < outputLength; ol++)
                {
                    float maxVal = float.NegativeInfinity;
                    int maxIdx = -1;
                    for (int i = 0; i < size; i++)
                    {
                        int idx = ol * size + i;
                        if (idx < length)
                        {
                            float val = input[b, c, idx];
                            if (val > maxVal)
                            {
                                maxVal = val;
                                maxIdx = idx;
                            }
                        }
                    }
                    output[b, c, ol] = maxVal;
                    maxIndices[b, c, ol] = maxIdx;
                }
            }
        }
        return output;
    }

    public virtual float[,,] MaxPooling1DInputGradient(float[,,] input, float[,,] outputGradient, int[,,] maxIndices)
    {
        int inputLength = input.GetLength(2);
        int batchSize = outputGradient.GetLength(0);
        int channels = outputGradient.GetLength(1);

        int outputLength = outputGradient.GetLength(2);
        float[,,] inputGradient = new float[batchSize, channels, inputLength];
        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int ol = 0; ol < outputLength; ol++)
                {
                    int maxIdx = maxIndices[b, c, ol];
                    if (maxIdx >= 0 && maxIdx < inputLength)
                    {
                        inputGradient[b, c, maxIdx] += outputGradient[b, c, ol];
                    }
                }
            }
        }
        return inputGradient;
    }

    public virtual float[,,,] MaxPooling2DOutput(float[,,,] input, int sizeHeight, int sizeWidth, out (int MaxIndexH, int MaxIndexW)[,,,] maxIndices)
    {
        int batchSize = input.GetLength(0);
        int channels = input.GetLength(1);
        int inputHeight = input.GetLength(2);
        int inputWidth = input.GetLength(3);

        Debug.Assert(inputHeight % sizeHeight == 0, "Input height must be divisible by pooling size height.");
        Debug.Assert(inputWidth % sizeWidth == 0, "Input width must be divisible by pooling size width.");

        int outputHeight = inputHeight / sizeHeight;
        int outputWidth = inputWidth / sizeWidth;

        float[,,,] output = new float[batchSize, channels, outputHeight, outputWidth];
        maxIndices = new (int MaxIndexH, int MaxIndexW)[batchSize, channels, outputHeight, outputWidth];

        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int oh = 0; oh < outputHeight; oh++)
                {
                    for (int ow = 0; ow < outputWidth; ow++)
                    {
                        float maxVal = float.NegativeInfinity;
                        int maxIdxH = -1;
                        int maxIdxW = -1;
                        for (int kh = 0; kh < sizeHeight; kh++)
                        {
                            for (int kw = 0; kw < sizeWidth; kw++)
                            {
                                int ih = oh * sizeHeight + kh;
                                int iw = ow * sizeWidth + kw;
                                if (ih < inputHeight && iw < inputWidth)
                                {
                                    float val = input[b, c, ih, iw];
                                    if (val > maxVal)
                                    {
                                        maxVal = val;
                                        maxIdxH = ih;
                                        maxIdxW = iw;
                                    }
                                }
                            }
                        }
                        output[b, c, oh, ow] = maxVal;
                        maxIndices[b, c, oh, ow] = (maxIdxH, maxIdxW); // Store as a tuple
                    }
                }
            }
        }
        return output;
    }

    public virtual float[,,,] MaxPooling2DInputGradient(float[,,,] input, float[,,,] outputGradient, (int MaxIndexH, int MaxIndexW)[,,,] maxIndices)
    {
        int batchSize = input.GetLength(0);
        int channels = input.GetLength(1);
        int inputHeight = input.GetLength(2);
        int inputWidth = input.GetLength(3);

        int outputHeight = outputGradient.GetLength(2);
        int outputWidth = outputGradient.GetLength(3);

        float[,,,] inputGradient = new float[batchSize, channels, inputHeight, inputWidth];
        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int oh = 0; oh < outputHeight; oh++)
                {
                    for (int ow = 0; ow < outputWidth; ow++)
                    {
                        (int ih, int iw) = maxIndices[b, c, oh, ow];
                        if (ih >= 0 && iw >= 0)
                        {
                            if (ih < inputHeight && iw < inputWidth)
                            {
                                inputGradient[b, c, ih, iw] += outputGradient[b, c, oh, ow];
                            }
                        }
                    }
                }
            }
        }
        return inputGradient;
    }

    public virtual float[,] GlobalAveragePooling1DOutput(float[,,] input)
    {
        int batchSize = input.GetLength(0);
        int channels = input.GetLength(1);
        int length = input.GetLength(2);

        float[,] output = new float[batchSize, channels];

        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                float sum = 0f;
                for (int l = 0; l < length; l++)
                {
                    sum += input[b, c, l];
                }
                output[b, c] = sum / length;
            }
        }
        return output;
    }

    public virtual float[,,] GlobalAveragePooling1DInputGradient(float[,,] input, float[,] outputGradient)
    {
        int batchSize = input.GetLength(0);
        int channels = input.GetLength(1);
        int length = input.GetLength(2);

        Debug.Assert(outputGradient.GetLength(0) == batchSize, "outputGradient batch size must match input batch size.");
        Debug.Assert(outputGradient.GetLength(1) == channels, "outputGradient channels must match input channels.");

        float[,,] inputGradient = new float[batchSize, channels, length];

        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                float distributedGrad = outputGradient[b, c] / length;
                for (int l = 0; l < length; l++)
                {
                    inputGradient[b, c, l] = distributedGrad;
                }
            }
        }

        return inputGradient;
    }

    public virtual float[,,,] Upsample2DOutput(float[,,,] input, int scaleHeight, int scaleWidth)
    {
        int batchSize = input.GetLength(0);
        int channels = input.GetLength(1);
        int inputHeight = input.GetLength(2);
        int inputWidth = input.GetLength(3);

        int outputHeight = inputHeight * scaleHeight;
        int outputWidth = inputWidth * scaleWidth;

        float[,,,] output = new float[batchSize, channels, outputHeight, outputWidth];
        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int h = 0; h < inputHeight; h++)
                {
                    for (int w = 0; w < inputWidth; w++)
                    {
                        float value = input[b, c, h, w];
                        for (int sh = 0; sh < scaleHeight; sh++)
                        {
                            for (int sw = 0; sw < scaleWidth; sw++)
                            {
                                output[b, c, h * scaleHeight + sh, w * scaleWidth + sw] = value;
                            }
                        }
                    }
                }
            }
        }
        return output;
    }

    public virtual float[,,,] Upsample2DInputGradient(float[,,,] input, float[,,,] outputGradient)
    {
        int batchSize = outputGradient.GetLength(0);
        int channels = outputGradient.GetLength(1);
        int outputHeight = outputGradient.GetLength(2);
        int outputWidth = outputGradient.GetLength(3);

        int inputHeight = input.GetLength(2);
        int inputWidth = input.GetLength(3);

        Debug.Assert(outputHeight % inputHeight == 0, "Output height must be divisible by input height.");
        Debug.Assert(outputWidth % inputWidth == 0, "Output width must be divisible by input width.");

        int scaleHeight = outputHeight / inputHeight;
        int scaleWidth = outputWidth / inputWidth;

        float[,,,] inputGradient = new float[batchSize, channels, inputHeight, inputWidth];
        for (int b = 0; b < batchSize; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                for (int h = 0; h < inputHeight; h++)
                {
                    for (int w = 0; w < inputWidth; w++)
                    {
                        float sum = 0.0f;
                        for (int sh = 0; sh < scaleHeight; sh++)
                        {
                            for (int sw = 0; sw < scaleWidth; sw++)
                            {
                                sum += outputGradient[b, c, h * scaleHeight + sh, w * scaleWidth + sw];
                            }
                        }
                        inputGradient[b, c, h, w] = sum;
                    }
                }
            }
        }
        return inputGradient;
    }

    #endregion

}
