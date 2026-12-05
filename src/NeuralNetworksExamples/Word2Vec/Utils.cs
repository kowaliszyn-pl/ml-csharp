// Neural Networks in C♯
// File name: Utils.cs
// www.kowaliszyn.pl, 2025 - 2026

using Spectre.Console;

using static NeuralNetworksExamples.Helpers.AccordUtils;
using static NeuralNetworksExamples.Helpers.ScottPlotUtils;

using static System.Console;

namespace NeuralNetworksExamples.Word2Vec;

internal static class Utils
{
    public static (Dictionary<string, int> wordToTokenId, List<string> tokenIdToWord, string[][] words) LoadAndPreprocessCorpus(string dataFileName)
    {
        // Sample corpus for demonstration
        string[] corpus = [.. File.ReadAllLines(Path.Combine(Program.Word2VecDataFolderPath, dataFileName))
            .Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => line.Trim().ToLower())];

        // Build vocabulary
        Dictionary<string, int> wordToTokenId = [];
        List<string> tokenIdToWord = [];

        // Remove 'the', 'a', 'and', 'in', 'on', 'to', 'is', 'are', 'has', 'have', 'of', 'for', 'with' and so on from the corpus
        HashSet<string> excludedWords = ["the", "a", "an", "and", "in", "on", "to", "is", "are", "has", "have", "of", "for", "with", "s", "be", "was"];
        char[] separators = [' ', '.', ',', '!', '?', ';', ':', '"', '\'', '(', ')', '[', ']', '{', '}', '<', '>', '/', '\\', '|', '-', '_', '+', '=', '*', '&', '^', '%', '$', '#', '@', '~', '`'];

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

        return (wordToTokenId, tokenIdToWord, words);
    }

    public static void SaveTsneReductionChart(float[,] learnedEmbeddings, List<string> tokenIdToWord, int randomSeed)
    {

        // Define groups of words to visualize in t-SNE plot

        List<List<string>> plotWords = [
            ["2", "3", "4", "9"],
            ["three", "two", "four", "nine"],
            ["denmark", "england", "poland", "sweden"],
            ["copenhagen", "london", "stockholm", "warsaw"],
            ["king", "kingdom", "monarch", "rules", "royal", "ruler", "rulers", "queen"],
            ["child", "daughter", "father", "mother", "parents", "son"],
            ["charles", "elizabeth", "frederik", "margrethe"]
        ];

        List<string> groups = [
            "Arabic numbers",
            "Numbers written in words",
            "Countries",
            "Cities",
            "Kindom",
            "Children-parents",
            "Names"
        ];

        int perplexity = 3;
        string outputPath = $"word2vec_embeddings_tsne_{perplexity}.png";

        float[,] reducedEmbeddings = TransformWithTsne(learnedEmbeddings, 2, perplexity, randomSeed);

        SaveWordVecGroupPointsAsPng(
            reducedEmbeddings,
            tokenIdToWord,
            plotWords,
            groups,
            title: "Word2Vec Embeddings (t-SNE)",
            xLabel: "t-SNE Component 1",
            yLabel: "t-SNE Component 2",
            xSize: 1200,
            ySize: 900,
            outputPath
        );

        ForegroundColor = ConsoleColor.Green;
        WriteLine($"\nt-SNE plot saved to {outputPath}");
        ResetColor();
    }

    public static void SavePcaReductionChart(float[,] embeddings, List<string> tokenIdToWord)
    {
        // Reduce dimensions to 2D using PCA. You can also select a different number of output dimensions, for example 3, for 3D visualization.
        float[,] reducedEmbeddings = TransformWithPca(embeddings, 2);
        string[] plotWords = ["king", "queen", "man", "woman", "boy", "girl", "male", "female", "daughter", "son", "sweden", "stockholm", "copenhagen", "denmark", "england", "london", "warsaw", "poland", "3", "iii", "9", "ix"];
        string outputPath = "word2vec_embeddings_pca.png";

        SaveWordvecPointsAsPng(
            reducedEmbeddings,
            tokenIdToWord,
            plotWords,
            title: "Word2Vec Embeddings (PCA)",
            xLabel: "PCA 1",
            yLabel: "PCA 2",
            xSize: 1200,
            ySize: 900,
            outputPath
        );

        ForegroundColor = ConsoleColor.Green;
        WriteLine($"\nPCA plot saved to {outputPath}");
        ResetColor();
    }

    public static void DisplayWordEmbeddings(float[,] embeddings, List<string> tokenIdToWord, int words)
    {
        WriteLine($"\nWord Embeddings");

        int embeddingDim = embeddings.GetLength(1);

        for (int tokenId = 0; tokenId < words; tokenId++)
        {
            string word = tokenIdToWord[tokenId];
            string embeddingVector = string.Join(", ", Enumerable.Range(0, embeddingDim).Select(j => embeddings[tokenId, j].ToString("F4")));

            AnsiConsole.MarkupLine($"[yellow]{word}[/] = [dim][[{embeddingVector}]][/]");
        }
    }

    public static void DisplayWordSimilarity(float[,] embeddings, List<string> tokenIdToWord, Dictionary<string, int> wordToTokenId)
    {
        WriteLine("\nWord Similarities");

        // Test some word similarities
        string[] testWords = ["king", "queen", "man", "woman", "boy", "girl", "flowers", "melody", "broken"];

        foreach (string word in testWords)
        {
            if (wordToTokenId.TryGetValue(word, out int tokenId))
            {
                // Find most similar words
                List<string> similarWords = FindSimilarWords(embeddings, tokenIdToWord, tokenId, topK: 4);
                AnsiConsole.MarkupLine($"[yellow]{word}[/] ≈ {string.Join(", ", similarWords)}");
            }
        }

        /*
         *  Produces:
         *  
         *  Word Similarities
         *  king ≈ queen (0,882), continent (0,670), royal (0,480), young (0,414)
         *  queen ≈ king (0,882), continent (0,583), rules (0,487), both (0,453)
         *  man ≈ woman (0,975), boy (0,798), young (0,752), son (0,687)
         *  woman ≈ man (0,975), young (0,756), boy (0,711), son (0,617)
         *  boy ≈ son (0,835), man (0,798), woman (0,711), daughter (0,706)
         *  girl ≈ daughter (0,912), margrethe (0,791), elizabeth (0,707), two (0,665)
         */

        WriteLine("\nWord Analogies");

        List<(string wordA, string wordB, string wordC)> analogies = [
            ("king", "man", "woman"),
            ("queen", "woman", "man"),
            ("man", "boy", "girl"),
            ("woman", "girl", "boy"),
            ("sweden", "stockholm", "copenhagen"),
            ("england", "london", "warsaw"),
            ("country", "poland", "america"),
            ("iii", "3", "9")
        ];

        int embeddingDim = embeddings.GetLength(1);

        foreach ((string? wordA, string? wordB, string? wordC) in analogies)
        {
            if (wordToTokenId.TryGetValue(wordA, out int tokenIdA) &&
                wordToTokenId.TryGetValue(wordB, out int tokenIdB) &&
                wordToTokenId.TryGetValue(wordC, out int tokenIdC))
            {
                float[] embeddingA = new float[embeddingDim];
                float[] embeddingB = new float[embeddingDim];
                float[] embeddingC = new float[embeddingDim];
                for (int i = 0; i < embeddingDim; i++)
                {
                    embeddingA[i] = embeddings[tokenIdA, i];
                    embeddingB[i] = embeddings[tokenIdB, i];
                    embeddingC[i] = embeddings[tokenIdC, i];
                }

                // Compute the analogy vector: A - B + C
                float[] analogyVector = new float[embeddingDim];
                for (int i = 0; i < embeddingDim; i++)
                {
                    analogyVector[i] = embeddingA[i] - embeddingB[i] + embeddingC[i];
                }

                // Find the most similar word to the analogy vector
                List<(string word, float similarity)> similarities = [];
                for (int tokenId = 0; tokenId < tokenIdToWord.Count; tokenId++)
                {
                    if (tokenId == tokenIdA || tokenId == tokenIdB || tokenId == tokenIdC)
                        continue; // Skip the words used in the analogy

                    float[] candidateEmbedding = new float[embeddingDim];
                    for (int i = 0; i < embeddingDim; i++)
                    {
                        candidateEmbedding[i] = embeddings[tokenId, i];
                    }
                    float similarity = CosineSimilarity(analogyVector, candidateEmbedding);
                    similarities.Add((tokenIdToWord[tokenId], similarity));
                }

                (string word, float similarity)[] bestMatches = [.. similarities.OrderByDescending(x => x.similarity)];

                AnsiConsole.MarkupLine($"[yellow]{wordA}[/] - [yellow]{wordB}[/] + [yellow]{wordC}[/] ≈ [green]{bestMatches[0].word}[/] [dim]({bestMatches[0].similarity:F3})[/], [green]{bestMatches[1].word}[/] [dim]({bestMatches[1].similarity:F3})[/], [green]{bestMatches[2].word}[/] [dim]({bestMatches[2].similarity:F3})[/], [green]{bestMatches[3].word}[/] [dim]({bestMatches[3].similarity:F3})[/]");
            }
        }

        /* Produces:
         * 
         * Word Analogies
         * king - man + woman ≈ queen (0,820), continent (0,778), not (0,709), country (0,586)
         * queen - woman + man ≈ king (0,780), royal (0,609), young (0,549), family (0,448)
         * man - boy + girl ≈ female (0,810), margrethe (0,733), elizabeth (0,651), ii (0,592)
         * woman - girl + boy ≈ man (0,760), state (0,505), royal (0,487), three (0,487)
         * sweden - stockholm + copenhagen ≈ denmark (0,972), rulers (0,729), called (0,686), england (0,539)
         * england - london + warsaw ≈ poland (0,888), ruler (0,830), who (0,827), denmark (0,756)
         * iii - 3 + 9 ≈ ix (0,989), frederik (0,815), nine (0,587), australia (0,567)
         * country - poland + america ≈ continent (0,605), europe (0,537), ii (0,530), 9 (0,530)
         */
    }

    private static List<string> FindSimilarWords(float[,] embeddings, List<string> tokenIdToWord, int queryTokenId, int topK)
    {
        // Compute cosine similarity with all words
        List<(string word, float similarity)> similarities = [];

        int embeddingDim = embeddings.GetLength(1);

        float[] queryEmbeddings = new float[embeddingDim];
        for (int i = 0; i < embeddingDim; i++)
        {
            queryEmbeddings[i] = embeddings[queryTokenId, i];
        }

        for (int tokenId = 0; tokenId < tokenIdToWord.Count; tokenId++)
        {
            if (tokenId == queryTokenId)
                continue; // Skip the query word itself

            float[] candidateEmbedding = new float[embeddingDim];
            for (int i = 0; i < embeddingDim; i++)
            {
                candidateEmbedding[i] = embeddings[tokenId, i];
            }

            float similarity = CosineSimilarity(queryEmbeddings, candidateEmbedding);
            similarities.Add((tokenIdToWord[tokenId], similarity));
        }

        return [.. similarities
            .OrderByDescending(x => x.similarity)
            .Take(topK)
            .Select(x => $"[green]{x.word}[/] [dim]({x.similarity:F3})[/]")];
    }

    private static float CosineSimilarity(float[] a, float[] b)
    {
        int dim = a.Length;
        float dotProduct = 0;
        float normA = 0;
        float normB = 0;

        for (int i = 0; i < dim; i++)
        {
            float valA = a[i];
            float valB = b[i];
            dotProduct += valA * valB;
            normA += valA * valA;
            normB += valB * valB;
        }

        float denominator = MathF.Sqrt(normA) * MathF.Sqrt(normB);
        return denominator > 0 ? dotProduct / denominator : 0;
    }
}
