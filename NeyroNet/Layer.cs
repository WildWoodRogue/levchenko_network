using System;
using System.IO;
using System.Net.Http.Headers;
using System.Runtime.Remoting.Metadata.W3cXsd2001;
using System.Runtime.Serialization.Formatters;
using System.Windows.Forms;

namespace Neyro.NeyroNet
{
    abstract class Layer
    {
        protected string name_Layer;
        string pathDirWeights;
        string pathFileWeights;
        protected int numofneurons;
        protected int numofprevneurons;
        protected const double learningrate = 0.5; //0.5
        protected const double momentum = 0.23d;  //0.2
        protected double[,] lastdeltaweights;
        protected Neuron[] neurons;

        protected double dropoutRate = 0.0; // 0.0 = без Dropout
        protected bool[] dropoutMask;

        public Neuron[] Neurons { get => neurons; set => neurons = value; }

        public double[] Data
        {
            set
            {
                for (int i = 0; i < numofneurons; i++)
                {
                    if (dropoutMask == null || dropoutMask[i])
                        Neurons[i].Activator(value);
                    else
                        Neurons[i].output = 0; // нейрон "выключен"
                }
            }
        }

        protected Layer(int non, int nopn, NeuronType nt, string nm_Layer)
        {
            numofneurons = non;
            numofprevneurons = nopn;
            Neurons = new Neuron[non];
            name_Layer = nm_Layer;
            pathDirWeights = AppDomain.CurrentDomain.BaseDirectory + "memory\\";
            pathFileWeights = pathDirWeights + name_Layer + "_memory.csv";

            lastdeltaweights = new double[non, nopn + 1];
            double[,] Weights;

            if (File.Exists(pathFileWeights))
                Weights = WeightInitialize(MemoryMode.GET, pathFileWeights);
            else
            {
                Directory.CreateDirectory(pathDirWeights);
                Weights = WeightInitialize(MemoryMode.INIT, pathFileWeights);
            }

            for (int i = 0; i < non; i++)
            {
                double[] tmp_weights = new double[nopn + 1];
                for (int j = 0; j < nopn + 1; j++)
                {
                    tmp_weights[j] = Weights[i, j];
                    Neurons[i] = new Neuron(tmp_weights, nt);
                }
            }

        }

        // 1 - все синоптические веса должны быть случайными величинами
        // 2 - для каждого нейрона мат. ожидание случайных величин должно равняться 0
        // 3 - среднеквадратическое отклонение должно равняться 1
        protected void ApplyDropout()
        {
            if (dropoutRate <= 0) return; // если dropout не нужен, ничего не делаем

            Random rand = new Random();
            dropoutMask = new bool[numofneurons];

            for (int i = 0; i < numofneurons; i++)
            {
                dropoutMask[i] = rand.NextDouble() > dropoutRate;
            }
        }

        public double[,] WeightInitialize(MemoryMode mm, string path)
        {
            char[] delim = new char[] { ';', ' ' };
            string[] tmpStrWeights;
            double[,] weights = new double[numofneurons, numofprevneurons + 1];


            switch (mm)
            {
                case MemoryMode.GET:
                    tmpStrWeights = File.ReadAllLines(path);
                    string[] memory_elemnt;
                    for (int i = 0; i < numofneurons; i++)
                    {
                        memory_elemnt = tmpStrWeights[i].Split(delim);
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            weights[i, j] = double.Parse(memory_elemnt[j].Replace(',', '.'),
                                System.Globalization.CultureInfo.InvariantCulture);
                        }
                    }
                    break;

                case MemoryMode.SET:
                    tmpStrWeights = new string[numofneurons];
                    for (int i = 0; i < numofneurons; i++)
                    {
                        string[] memory_elemnt_set = new string[numofprevneurons + 1];
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            memory_elemnt_set[j] = Neurons[i].Weights[j].ToString(System.Globalization.CultureInfo.InvariantCulture);
                        }
                        tmpStrWeights[i] = string.Join(";", memory_elemnt_set);
                    }
                    File.WriteAllLines(path, tmpStrWeights);
                    break;

                case MemoryMode.INIT:
                    Random rand = new Random();
                    for (int i = 0; i < numofneurons; i++)
                    {
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            weights[i, j] = rand.NextDouble() - 0.5;
                        }
                    }
                    break;
            }

            return weights;
        }

        abstract public void Recognize(Network net, Layer nextLayer); // для прямых проходов
        abstract public double[] BackwardPass(double[] stuff); // для обратных


    }
}
