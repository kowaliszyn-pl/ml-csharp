// Neural Networks in C♯
// File name: SiLU2D.cs
// www.kowaliszyn.pl, 2025 - 2026

using System;
using System.Collections.Generic;
using System.Text;

namespace NeuralNetworks.Operations.ActivationFunctions;

// TODO: implement SiLU2D activation function
public class SiLU2D: ActivationFunction<float[,], float[,]>
{
    protected override float[,] CalcOutput(bool inference)
        => throw new NotImplementedException();

    protected override float[,] CalcInputGradient(float[,] outputGradient)
        => throw new NotImplementedException();

    public override string ToString()
    => "SiLU2D";
}
