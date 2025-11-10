using System;
using System.Data;
using System.Drawing;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using PI_32_2_konevtsov.NeuroNet;

namespace PI_32_2_konevtsov
{
    public partial class FormMain: Form
    {
        HiddenLayer hiddenLayer; // потом убрать
        private double[] inputPixel;
        private Network network;

        // конструктор
        public FormMain()
        {
            InitializeComponent();
            inputPixel = new double[15];
            network = new Network();
        }

        private void Form1_Load(object sender, EventArgs e)
        {

        }

        // обработчик кнопок
        private void Changind_pixel(object sender, EventArgs e) 
        {
            // если кнопка белая
            if (((Button)sender).BackColor == Color.White)
            {
                ((Button)sender).BackColor = Color.Black; // меняем цвет 
                inputPixel[((Button)sender).TabIndex] = 1d; // меняем значение в массиве
            }
            else  // если кнопка уже черная
            {
                ((Button)sender).BackColor = Color.White; // меняем цвет 
                inputPixel[((Button)sender).TabIndex] = 0d; // меняем значение в массиве
            }
        }

        private void button16_Click(object sender, EventArgs e)                         // ============================================================================================================
        {
            hiddenLayer = new HiddenLayer(7, 13, NeuronType.Hidden, nameof(hiddenLayer));
        }



        // обработчик кнопки "Распознать"
        private void buttonRecognise_Click(object sender, EventArgs e)
        {
            network.ForwardPass(network, inputPixel);
            labelOutPut.Text = network.Fact.ToList().IndexOf(network.Fact.Max()).ToString();
            labelProbability.Text = (100 * network.Fact.Max()).ToString("0.00") + "%";
        }
        // обработчик события клика кнопки "обучить"
        private void buttonTrain_Click(object sender, EventArgs e)
        {
            network.Train(network);

            for (int i = 0; i < network.e_error_avr.Length; i++)
            {
                chart_Eavr.Series[0].Points.AddY(network.e_error_avr[i]);
            }
            MessageBox.Show("Обучение успешно завершено.","информация", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
    }
}
