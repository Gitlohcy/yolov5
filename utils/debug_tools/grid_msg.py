
import pandas as pd
from IPython.core.display import HTML, display

class GridMsg:
    def __init__(self, header: str=None):
        self.header = header
        self.msg = []
        self.content = []
    
    def set_max_width(self, max_colwidth):
        pd.set_option('display.max_colwidth', max_colwidth)

    def reset_max_width(self):
        pd.reset_option('display.max_colwidth')
    
    def copy_content(self, content):
        if isinstance(content, np.ndarray):
            return content.copy()
        
        elif torch.is_tensor(content):
            return content.clone()

        else:
            return content

    def add(self, msg:str, content, copy=True):
        content = str(self.copy_content(content) if copy else content)
        self.msg.append(str(msg))
        self.content.append(content)
        return self

    def add_dict(self, dict_):
        {self.add(k,v) for k,v in dict_.items()}
        return self


    def set_df_style(self):
        dfStyler = self.df.style.set_properties(**{
            'text-align': 'left',
            'white-space': 'pre-wrap'
        })
        self.styled_df = dfStyler.set_table_styles([dict(selector='th', props=[('text-align', 'left')])])

    def set_caption(self, color='white', padding="5px"):
        '''color cant be None'''
        styles = [
            dict(selector="caption",
                props=[("text-align", "center"), ("font-size", "120%"), ("padding", padding),
                        ("color", color)])
        ]

        self.styled_df = self.styled_df.set_caption(self.header).set_table_styles(styles)

    def create_df(self):
        index = [0] if len(self.content) == 1 else range(len(self.content)) # handle scalar record
        self.df = pd.DataFrame({'msg': self.msg, 'content': self.content}, index=index)

    def show(self, max_width=200):
        self.create_df()
        self.set_df_style()
        self.set_caption()
        self.set_max_width(max_width)
        display(self.styled_df)
        self.reset_max_width()
        