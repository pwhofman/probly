.. _demos:

Demos
=====

What ``probly`` makes of real models and data. Every demo was computed once with ``probly``, and its
page shows the result, interactive where that helps. The scripts that computed it are in the
repository, next to its page, so that you can run it again or adapt it to your own models and data.

Demos are not :doc:`examples <../examples>`: the examples run with every build of this documentation
and show how to use the API, step by step. A demo is a computation that takes too long or needs too
large a model to run with the docs, and its page shows what comes out of it.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Hurricane Milton: where the uncertainty comes from
      :link: milton/index
      :link-type: doc
      :img-top: /_static/demos/milton.png
      :img-alt: The Milton demo: the runs of WeatherNext's forecast of Hurricane Milton over the Gulf of
                Mexico, with their uncertainty split into the part that varies from run to run
                (aleatoric, blue) and the part where the models disagree (epistemic, red).

      WeatherNext's forecast of Hurricane Milton, four days ahead: ``probly`` splits the uncertainty of
      its runs into what varies from run to run (aleatoric) and where its models disagree (epistemic).

   .. grid-item-card:: Selective prediction: knowing when not to answer
      :link: selective_prediction/index
      :link-type: doc
      :img-top: /_static/demos/selective_prediction.png
      :img-alt: The selective prediction demo: small satellite photos, of which a classifier answers those with a blue
                frame and abstains on the grey ones, next to the curve of its error rate against the
                share of photos it answers.

      An ensemble classifies satellite photos and abstains where it is too uncertain: ``probly`` finds the
      threshold that keeps its error rate below a target.

.. toctree::
   :hidden:

   milton/index
   selective_prediction/index
