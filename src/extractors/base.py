from abc import ABC, abstractmethod


class BaseExtractor(ABC):
    model_type: str
    available_output: tuple = ("cls",)

    @abstractmethod
    def extract(self, imaging_paths): ...
