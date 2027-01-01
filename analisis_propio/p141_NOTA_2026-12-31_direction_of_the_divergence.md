# p141: direction of the divergence term of the evidential loss (note of 31 Dec 2026)

`p141_evidential_twins.py` computes the regularizer as the Kullback-Leibler divergence from the learned Dirichlet
distribution (after masking the evidence of the correct class) to the uniform one, which is equation 3 of Yoon and Sael
(`pakdd/papers/texto_completo/yoon2025_evidential_document_reranking.txt`, line 211). The released training code of the
authors (`AL_ENN.py`, function `KL_flat_dirichlet`, called by `dir_prior_mult_likelihood_loss`) computes the divergence
in the reverse direction, from the uniform distribution to the learned one. The note of 26 Dec and the docstring of
`evidential_loss` say that the loss is that of `dir_prior_mult_likelihood_loss`; that holds for the type II maximum
likelihood term, the masking and the annealing, and not for the direction of the divergence.

Found by an independent review (`articulo_b/review_a_posterior_al_cierre_2026-12-31/informe.md`, finding 1) and
checked here against both sources. The script is kept as it was run. The article states the difference in its
limitations, and the results of `p141i` describe the model trained here.
