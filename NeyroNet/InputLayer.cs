using System;
using System.IO;
using System.Windows.Forms;

namespace Neyro.NeyroNet
{
    class InputLayer
    {
        private double[,] trainset;//100 изобржений в обуч выборке
        private double[,] testset;// 10 изображ в тест выборке

        public double[,] Trainset { get => trainset; }
        public double[,] Testset { get => testset; }



        public InputLayer(NetworkMode nm)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory;
            string[] tmpArrStr;
            string[] tmpStr;

            switch (nm)
            {
                case NetworkMode.Train:
                    tmpArrStr = File.ReadAllLines(path + "train.txt");
                    trainset = new double[tmpArrStr.Length, 16];
                    for (int i = 0; i < tmpArrStr.Length; i++)
                    {
                        tmpStr = tmpArrStr[i].Split(' ');
                        for (int j = 0; j < 16; j++)
                        {
                            trainset[i, j] = double.Parse(tmpStr[j]);
                        }
                    }
                    Shuffling_Array_Rows(trainset);//пертасовка обучабщей выборки фишера-Йетса
                    break;

                case NetworkMode.Test:
                    tmpArrStr = File.ReadAllLines(path + "test.txt");
                    testset = new double[tmpArrStr.Length, 16];
                    for (int i = 0; i < tmpArrStr.Length; i++)
                    {
                        tmpStr = tmpArrStr[i].Split(' ');
                        for (int j = 0; j < 16; j++)
                        {
                            testset[i, j] = double.Parse(tmpStr[j]);
                        }
                    }
                    Shuffling_Array_Rows(testset);//пертасовка обучабщей выборки фишера-Йетса
                    break;


            }
        }
        public void Shuffling_Array_Rows(double[,] arr)
        {
            Random rand = new Random();
            int rowCount = arr.GetLength(0);
            int colCount = arr.GetLength(1);

            for (int i = rowCount - 1; i > 0; i--)
            {
                int j = rand.Next(i + 1);

                for (int k = 0; k < colCount; k++)
                {
                    double temp = arr[i, k];
                    arr[i, k] = arr[j, k];
                    arr[j, k] = temp;
                }
            }
        }

    }

}
