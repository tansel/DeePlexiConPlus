"""DeePlexiConPlus: barcode demultiplexing of nanopore direct RNA reads from the raw signal.

Successor to DeePlexiCon (Smith et al., Genome Research 2020). DeePlexiCon turned each barcode
signal into a Gramian Angular Summation Field image and classified it with a 2D ResNet-20.
DeePlexiConPlus resamples the barcode signal to a fixed length and classifies it with a 1D
ResNet-18, so the network learns its own representation of the signal.
"""
__version__ = "0.1.0.dev0"
