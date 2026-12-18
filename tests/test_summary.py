import unittest
import pandas as pd
from voc.summary import metrics,report

class Checks(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(dict(feedback_id=['A','B','C'],comment=['Late','Late',' '],
            sentiment=['negative','negative',None],theme=['Delivery','Delivery',None]))
        self.m = metrics(self.df)
        self.answer = dict(overview='Delivery delays reported.',issues=[
            dict(id='I1',finding='Late delivery.',action='Review delays.')])

    def test_rows(self):
        self.assertEqual(self.m['total'],2)
        self.assertEqual(self.m['issues'][0]['count'],2)
    def test_quote(self):
        self.assertIn('“Late” (A)',report(self.m,self.answer))
    def test_invented_number(self):
        self.answer['overview']='Up by 90%'
        self.assertRaises(ValueError,report,self.m,self.answer)
    def test_unknown_id(self):
        self.answer['issues'][0]['id']='I4'
        self.assertRaises(ValueError,report,self.m,self.answer)
    def test_incomplete(self):
        self.df.loc[0,'theme']=''
        self.assertRaises(ValueError,metrics,self.df)
    def test_no_complaints(self):
        self.df['sentiment']='positive'
        self.assertEqual(metrics(self.df)['issues'],[])
    def test_timeout(self):
        from unittest.mock import patch
        from voc.summary import generate
        with patch.dict('os.environ',{'LLM_PROVIDER':'openai','OPENAI_API_KEY':'test','OPENAI_MODEL':'test'}), patch('voc.summary_llm.urlopen',side_effect=TimeoutError):
            self.assertRaisesRegex(ValueError,'timed out',generate,self.m)

    def test_duplicate_id(self):
        self.answer['issues'] *= 2
        self.assertRaises(ValueError,report,self.m,self.answer)

    def test_bad_json(self):
        from unittest.mock import patch
        from voc.summary import generate
        with patch('voc.summary_llm.ask',return_value='bad'):
            self.assertRaisesRegex(ValueError,'Invalid model JSON',generate,self.m)

    def test_limit(self):
        from unittest.mock import patch
        from urllib.error import HTTPError
        from voc.summary import generate
        with patch.dict('os.environ',{'LLM_PROVIDER':'gemini','GEMINI_API_KEY':'test','GEMINI_MODEL':'test'}), patch('voc.summary_llm.urlopen',side_effect=HTTPError('test',429,'limit',{},None)):
            self.assertRaisesRegex(ValueError,'Rate limit',generate,self.m)
