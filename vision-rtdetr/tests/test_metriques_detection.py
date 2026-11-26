"""Controles independants de PyTorch pour les metriques du projet."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from metriques_detection import bilan_detection,iou


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.gt={'images':[{'id':1,'file_name':'a.jpg','width':100,'height':100},
                           {'id':2,'file_name':'b.jpg','width':100,'height':100}],
            'annotations':[{'image_id':1,'category_id':0,'bbox':[0,0,10,10]},
                           {'image_id':1,'category_id':0,'bbox':[50,50,10,10]}]}

    def prediction(self,image,box,score=.9):
        return {'image_id':image,'category_id':0,'bbox':box,'score':score}

    def test_iou_connue(self):
        self.assertEqual(iou([0,0,2,2],[0,0,1,2]),.5)
        self.assertEqual(iou([0,0,1,1],[2,2,3,3]),0)

    def test_doublons_et_image_negative(self):
        pred=[self.prediction(1,[0,0,10,10]),self.prediction(1,[0,0,10,10],.8),self.prediction(2,[0,0,10,10])]
        r=bilan_detection(self.gt,pred)
        self.assertEqual((r['tp'],r['fp'],r['fn']),(1,2,1))
        self.assertEqual(r['iou_tp'],1)
        self.assertEqual(r['iou_globale'],.5)
        self.assertEqual(r['matrice'],[[1,1],[2,None]])

    def test_predictions_absentes(self):
        r=bilan_detection(self.gt,[])
        self.assertEqual(r['fn'],2)
        self.assertIsNone(r['iou_tp'])
        self.assertEqual(r['iou_globale'],0)

    def test_seuil_de_confiance(self):
        r=bilan_detection(self.gt,[self.prediction(1,[0,0,10,10],.3)],confiance=.4)
        self.assertEqual(r['tp'],0)
        self.assertEqual(r['fp'],0)

    def test_rectangles_limites_aux_bords(self):
        r=bilan_detection(self.gt,[self.prediction(1,[-5,0,15,10])])
        self.assertEqual(r['iou_tp'],1)

    def test_image_inconnue(self):
        with self.assertRaises(ValueError):
            bilan_detection(self.gt,[self.prediction(99,[0,0,10,10])])


if __name__=='__main__':
    unittest.main()
