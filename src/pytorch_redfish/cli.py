"""Console script for pytorch_redfish."""

import typer
from rich.console import Console

import torch
from torch.optim import SGD
from pytorch_redfish import utils, RedFish


app = typer.Typer()
console = Console()


@app.command()
def debug():
    """Console script for pytorch_redfish."""
    torch.manual_seed(42)
    from pytorch_redfish import debug_utils
    console.print("Debugging...")
    model, loss_fn = debug_utils.load_debug_model()
    preconditioner = RedFish(model, loss_fn)
    optimizer = SGD(model.parameters(), lr=0.001, momentum=0.9)
    data = debug_utils.load_data()
    it = data.__iter__()
    features, labels = next(it)

    utils.prepare_precondition_step(model, preconditioner, features)

    outputs = model(features)
    pre_loss = loss_fn(outputs, labels)
    console.print(f"Initial loss: {pre_loss.item():.4f}")
    pre_loss.backward()
    preconditioner.step()
    optimizer.step()

    outputs = model(features)
    post_loss = loss_fn(outputs, labels)
    console.print(f"Post-preconditioner loss: {post_loss.item():.4f}")

    console.print("Debugging complete.")

@app.command()
def test():
    """Console script for pytorch_redfish."""
    console.print("Replace this message by putting your code into "
               "pytorch_redfish.cli.main")
    console.print("See Typer documentation at https://typer.tiangolo.com/")
    utils.do_something_useful()


if __name__ == "__main__":
    app()
