---
layout: default
description: "Lorenzo Sciarretta, AI/ML researcher at ETH Zürich working on LLMs, multi-LLM agent systems, cooperative AI, post-training and weight-space learning."
seo:
  type: Person
---

<h1>Lorenzo Sciarretta</h1>

<div class="intro">
  <div>
    <p>I research how multiple large language models can work together: coordinate, agree, and reason as a team. I'm currently doing this at the <a href="https://disco.ethz.ch/">DISCO Lab</a>, ETH Zürich.</p>
    <p>I'm finishing a Master's in Computer Science at ETH Zürich and the University of St. Gallen. My work sits between multi-agent LLM systems, weight-space learning, and post-training. I like systems that learn how to learn, models small enough to live on a chip, and clean abstractions that survive contact with reality.</p>
    <p>I'm open to collaborations. If you work on post-training of LLMs, on the emergent behaviours that appear during pre-training and post-training and how they relate to model architecture, or on cooperative AI, I'd be glad to hear from you: <a href="mailto:lorenzo.sciarretta@unisg.ch">write me an email</a>.</p>
  </div>
  <aside class="profile">
    <img src="{{ '/assets/profile_pic.jpg' | relative_url }}" alt="Lorenzo Sciarretta" width="439" height="480">
    <div>
      <ul class="facts">
        <li>Zürich, Switzerland</li>
        <li>MSc Computer Science, HSG &amp; ETH Zürich</li>
        <li>BSc Computer Science and Engineering, Politecnico di Milano</li>
      </ul>
      <p class="icons">
        <a href="https://github.com/L-Neur0" aria-label="GitHub" title="GitHub">{% include icon-github.svg %}</a>
        <a href="https://www.linkedin.com/in/lorenzo-sciarretta-026623218" aria-label="LinkedIn" title="LinkedIn">{% include icon-linkedin.svg %}</a>
        <a href="mailto:lorenzo.sciarretta@unisg.ch" aria-label="Email" title="Email">{% include icon-mail.svg %}</a>
      </p>
    </div>
  </aside>
</div>

<h2>Publications</h2>
{% include publications.html %}

<h2>Experience</h2>

<h3>Research</h3>
{% include experience-research.html %}
<h3>Industry</h3>
{% include experience-industry.html %}

<h2>Grants</h2>
<ul class="entries">
  <li>
    <span class="when">2026</span>
    <span><span class="what">Compute grant <a href="https://www.swiss-ai.org/">SwissAI</a>, student contributor</span><span class="detail">16,000 GH200 GPU-hours on CSCS Alps</span></span>
  </li>
</ul>

<h2>Selected projects</h2>
<ul class="entries">
  <li>
    <span class="when">2026</span>
    <span><a class="what" href="{{ '/projects/alphagomoku/' | relative_url }}">AlphaGOmoku</a><span class="detail">Self-playing Gomoku agent in the style of AlphaZero, vibe-coded in a weekend with Gemini CLI.</span></span>
  </li>
  <li>
    <span class="when">2025</span>
    <span><a class="what" href="https://github.com/L-Neur0/Simple-Local-RAG">Simple Local RAG</a><span class="detail">Fully local retrieval-augmented generation with open-weight LLMs.</span></span>
  </li>
</ul>
<p>More in <a href="{{ '/research/' | relative_url }}">research</a> and <a href="{{ '/projects/' | relative_url }}">projects</a>.</p>

<h2>Notes</h2>
<p>Notes condensed from coursework and reading:</p>
{% include notes-tracks.html %}
