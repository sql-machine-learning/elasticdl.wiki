<font size="3" color="red">This is some text!</font>
<font size="2" color="blue">This is some text!</font>
<font face="verdana" color="green"  size="3">This is some text!</font>


<table>
  <tr>定义表格、行、列</th>
</table>

<table border="1">
  <tr>
    <th> bgcolor=red>Month</th>
    <th>Savings</th>
  </tr>
  <tr>
    <td>January</td>
    <td>$100</td>
  </tr>
</table>

<tr valign="bottom"><td>
<div class="highlight highlight-source-c++"><pre>#<span class="pl-k">include</span> <span class="pl-s"><span class="pl-pds">&lt;</span>iostream<span class="pl-pds">&gt;</span></span>

#<span class="pl-k">include</span> <span class="pl-s"><span class="pl-pds">"</span>torch/script.h<span class="pl-pds">"</span></span>
#<span class="pl-k">include</span> <span class="pl-s"><span class="pl-pds">"</span>torch/optim.h<span class="pl-pds">"</span></span>

<span class="pl-k">int</span> <span class="pl-en">main</span>() {
  <span class="pl-k">int</span> N = <span class="pl-c1">64</span>, D_in = <span class="pl-c1">1000</span>, H = <span class="pl-c1">100</span>, D_out = <span class="pl-c1">10</span>;
  <span class="pl-k">double</span> learning_rate = <span class="pl-c1">1e-3</span>;

  <span class="pl-k">auto</span> x = <span class="pl-c1">torch::randn</span>({N, D_in},
                        <span class="pl-c1">at::TensorOptions</span>().<span class="pl-c1">requires_grad</span>(<span class="pl-c1">false</span>));
  <span class="pl-k">auto</span> y = <span class="pl-c1">torch::randn</span>({N, D_out},
                        <span class="pl-c1">at::TensorOptions</span>().<span class="pl-c1">requires_grad</span>(<span class="pl-c1">false</span>));

  <span class="pl-c"><span class="pl-c">//</span> The Adam optimizer wants parameters in a std::vector.</span>
  std::vector&lt;at::Tensor&gt; params = {
    <span class="pl-c1">torch::randn</span>({D_in, H},
                 <span class="pl-c1">at::TensorOptions</span>().<span class="pl-c1">requires_grad</span>(<span class="pl-c1">true</span>)),
    <span class="pl-c1">torch::randn</span>({H, D_out},
                 <span class="pl-c1">at::TensorOptions</span>().<span class="pl-c1">requires_grad</span>(<span class="pl-c1">true</span>))};

  <span class="pl-c"><span class="pl-c">//</span> Build the optimizer.</span>
  torch::optim::Adam <span class="pl-smi">adam</span>(params,
                          <span class="pl-c1">torch::optim::AdamOptions</span>(learning_rate));

  <span class="pl-c"><span class="pl-c">//</span> Make quick references for using in the forward pass.</span>
  <span class="pl-k">const</span> at::Tensor &amp; w1 = adam.<span class="pl-c1">parameters</span>()[<span class="pl-c1">0</span>];
  <span class="pl-k">const</span> at::Tensor &amp; w2 = adam.<span class="pl-c1">parameters</span>()[<span class="pl-c1">1</span>];

  <span class="pl-k">for</span> (<span class="pl-k">int</span> i = <span class="pl-c1">0</span>; i &lt; <span class="pl-c1">500</span>; ++i) {
    <span class="pl-k">auto</span> y_pred = <span class="pl-c1">at::mm</span>(<span class="pl-c1">at::clamp</span>(<span class="pl-c1">at::mm</span>(x, w1), <span class="pl-c1">0</span>), w2);
    <span class="pl-k">auto</span> loss = <span class="pl-c1">at::sum</span>(<span class="pl-c1">at::pow</span>(<span class="pl-c1">at::sub</span>(y_pred, y), <span class="pl-c1">2</span>));

    <span class="pl-k">if</span> ((i % <span class="pl-c1">100</span>) == <span class="pl-c1">99</span>) {
      std::cout &lt;&lt; <span class="pl-s"><span class="pl-pds">"</span>loss = <span class="pl-pds">"</span></span> &lt;&lt; loss &lt;&lt; std::endl;
    }

    adam.<span class="pl-c1">zero_grad</span>();
    loss.<span class="pl-c1">backward</span>();
    adam.<span class="pl-c1">step</span>();
  }
  <span class="pl-k">return</span> <span class="pl-c1">0</span>;
}</pre></div>
</td><td>
<div class="highlight highlight-source-go"><pre><span class="pl-k">package</span> main

<span class="pl-k">import</span> (
	<span class="pl-s">"fmt"</span>

	at <span class="pl-s">"github.com/gotorch/gotorch/aten"</span>
	<span class="pl-s">"github.com/gotorch/gotorch/torch"</span>
	<span class="pl-s">"github.com/gotorch/gotorch/torch/optim"</span>
)

<span class="pl-k">func</span> <span class="pl-en">main</span>() {
	<span class="pl-s1">N</span>, <span class="pl-s1">D_in</span>, <span class="pl-s1">H</span>, <span class="pl-s1">D_out</span> <span class="pl-c1">:=</span> <span class="pl-c1">64</span>, <span class="pl-c1">1000</span>, <span class="pl-c1">100</span>, <span class="pl-c1">10</span>
	<span class="pl-s1">learning_rate</span> <span class="pl-c1">:=</span> <span class="pl-c1">1e-3</span>

	<span class="pl-s1">x</span> <span class="pl-c1">:=</span> <span class="pl-s1">torch</span>.<span class="pl-en">RandN</span>([]<span class="pl-smi">int</span>{<span class="pl-s1">N</span>, <span class="pl-s1">Din</span>},
		<span class="pl-s1">at</span>.<span class="pl-en">TensorOptions</span>().<span class="pl-en">RequiresGrad</span>(<span class="pl-c1">false</span>))
	<span class="pl-s1">y</span> <span class="pl-c1">:=</span> <span class="pl-s1">torch</span>.<span class="pl-en">RandN</span>([]<span class="pl-smi">int</span>{<span class="pl-s1">N</span>, <span class="pl-s1">Dout</span>},
		<span class="pl-s1">at</span>.<span class="pl-en">TensorOptions</span>().<span class="pl-en">RequiresGrad</span>(<span class="pl-c1">false</span>))

	<span class="pl-s1">params</span> <span class="pl-c1">:=</span> []at.<span class="pl-smi">Tensor</span>{
		<span class="pl-s1">torch</span>.<span class="pl-en">RandN</span>([]<span class="pl-smi">int</span>{<span class="pl-s1">Din</span>, <span class="pl-s1">H</span>},
			<span class="pl-s1">at</span>.<span class="pl-en">TensorOptions</span>().<span class="pl-en">RequiresGrad</span>(<span class="pl-c1">true</span>)),
		<span class="pl-s1">torch</span>.<span class="pl-en">RandN</span>([]<span class="pl-smi">int</span>{<span class="pl-s1">H</span>, <span class="pl-s1">Dout</span>},
			<span class="pl-s1">at</span>.<span class="pl-en">TensorOptions</span>().<span class="pl-en">RequiresGrad</span>(<span class="pl-c1">true</span>)),
	}

	<span class="pl-s1">adam</span> <span class="pl-c1">:=</span> <span class="pl-s1">optim</span>.<span class="pl-en">NewAdam</span>(<span class="pl-s1">params</span>, <span class="pl-s1">optim</span>.<span class="pl-en">AdamOptions</span>(<span class="pl-s1">learning_rate</span>))

	<span class="pl-s1">w1</span> <span class="pl-c1">:=</span> <span class="pl-s1">adam</span>.<span class="pl-en">parameters</span>()[<span class="pl-c1">0</span>]
	<span class="pl-s1">w2</span> <span class="pl-c1">:=</span> <span class="pl-s1">adam</span>.<span class="pl-en">parameters</span>()[<span class="pl-c1">1</span>]

	<span class="pl-k">for</span> <span class="pl-s1">i</span> <span class="pl-c1">:=</span> <span class="pl-c1">0</span>; <span class="pl-s1">i</span> <span class="pl-c1">&lt;</span> <span class="pl-c1">500</span>; <span class="pl-s1">i</span><span class="pl-c1">++</span> {
		<span class="pl-s1">y_pred</span> <span class="pl-c1">:=</span> <span class="pl-s1">at</span>.<span class="pl-en">Sum</span>(<span class="pl-s1">at</span>.<span class="pl-en">Clamp</span>(<span class="pl-s1">at</span>.<span class="pl-en">MM</span>(<span class="pl-s1">x</span>, <span class="pl-s1">w1</span>), <span class="pl-c1">0</span>), <span class="pl-s1">w2</span>)
		<span class="pl-s1">loss</span> <span class="pl-c1">:=</span> <span class="pl-s1">at</span>.<span class="pl-en">Sum</span>(<span class="pl-s1">at</span>.<span class="pl-en">Pow</span>(<span class="pl-s1">at</span>.<span class="pl-en">Sub</span>(<span class="pl-s1">y_pred</span>, <span class="pl-s1">y</span>), <span class="pl-c1">2</span>))

		<span class="pl-k">if</span> <span class="pl-s1">i</span><span class="pl-c1">%</span><span class="pl-c1">100</span> <span class="pl-c1">==</span> <span class="pl-c1">0</span> {
			<span class="pl-s1">fmt</span>.<span class="pl-en">Println</span>(<span class="pl-s">"loss = "</span>, <span class="pl-s1">loss</span>)
		}

		<span class="pl-s1">adam</span>.<span class="pl-en">ZeroGrad</span>()
		<span class="pl-s1">loss</span>.<span class="pl-en">Backward</span>()
		<span class="pl-s1">adam</span>.<span class="pl-en">Step</span>()
	}
}</pre></div>
</td></tr>